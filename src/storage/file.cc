// ==============================================================================
// kvstore/storage/file.cc - POSIX File Implementation (C++23)
// ==============================================================================
// PosixFile: RAII wrapper over a POSIX file descriptor exposing positioned
// I/O (pread/pwrite) for the page-oriented storage layer.
//
// Design notes:
//   - Errors are returned as std::expected<T, FileError>; the I/O path does not
//     throw. errno is captured at the failure site (see IoErrorFromErrno).
//   - Transfers complete in full or fail: Read()/Write() loop over partial
//     syscalls (2 GiB per-call cap, EINTR), and only EOF or an errno ends one
//     early. A failed Write() may still have modified part of the range.
//   - Positioned I/O never touches the shared file offset, so concurrent
//     Read() calls on one PosixFile require no external locking.
//
// ==============================================================================

#include "kvstore/storage/file.h"

#include <utility>      // std::exchange, std::move
#include <fcntl.h>      // open(), O_RDWR, O_CREAT, fallocate()
#include <unistd.h>     // close(), pread(), pwrite(), fdatasync(), ftruncate()
#include <sys/file.h>   // flock(), LOCK_EX, LOCK_NB
#include <sys/stat.h>   // fstat(), struct stat
#include <cerrno>       // errno
#include <format>       // std::format (C++23)
#include <system_error> // std::system_category()

namespace kvstore::storage {

// ==============================================================================
// Default Env
// ==============================================================================

namespace {

class PosixEnv final : public Env {
public:
    FileResult<std::unique_ptr<File>> OpenFile(std::string_view path,
                                               bool create_if_missing) override {
        auto file = PosixFile::Open(path, create_if_missing);
        if (!file) [[unlikely]] {
            return std::unexpected(std::move(file.error()));
        }
        return std::make_unique<PosixFile>(std::move(*file));
    }
};

}  // namespace

Env* Env::Default() {
    // Function-local static: thread-safe init, and intentionally leaked so it
    // outlives any static DB handle destroyed at exit.
    static Env* const env = new PosixEnv();
    return env;
}

// ==============================================================================
// Helper Function
// ==============================================================================

namespace {

// Builds an IoError from the current errno; call before anything that can
// clobber it. system_category().message() returns an owned string, so it is
// safe under concurrent Read() calls.

[[nodiscard]] std::unexpected<FileError> IoErrorFromErrno(
    std::string_view context,
    std::string_view path
) {
    return std::unexpected(FileError::IoError(std::format(
        "{} '{}': {}", context, path, std::system_category().message(errno))));
}

}  // namespace

// ==============================================================================
// Destructor
// ==============================================================================

PosixFile::~PosixFile() {
    // close() errors are ignored; durability is established by Sync(), not close().
    // fd_ == -1 denotes a moved-from or default-constructed file.
    if (IsOpen()) {
        ::close(fd_);
    }
}

// ==============================================================================
// Move Operations
// ==============================================================================

PosixFile::PosixFile(PosixFile&& other) noexcept
    : fd_(std::exchange(other.fd_, -1))
    , path_(std::move(other.path_))
    , sync_failed_(std::exchange(other.sync_failed_, false))
{
}

PosixFile& PosixFile::operator=(PosixFile&& other) noexcept {
    // Self-move guard: the close below would otherwise discard the descriptor.
    if (this != &other) {
        if (IsOpen()) {
            ::close(fd_);
        }

        fd_ = std::exchange(other.fd_, -1);
        path_ = std::move(other.path_);
        sync_failed_ = std::exchange(other.sync_failed_, false);
    }
    return *this;
}

// ==============================================================================
// Open
// ==============================================================================

FileResult<PosixFile> PosixFile::Open(std::string_view path, bool create_if_missing) {
    // O_RDWR: a single descriptor serves both page reads and writes.
    // O_CLOEXEC: keep the descriptor, and the flock() held through it, from
    // leaking into exec'd children.
    int flags = O_RDWR | O_CLOEXEC;

    if (create_if_missing) {
        flags |= O_CREAT;
    }

    // 0644 applies only when O_CREAT creates the file. open() needs a
    // NUL-terminated path, so copy into a std::string (also kept as path_ for
    // diagnostics).
    std::string path_str(path);
    int fd = ::open(path_str.c_str(), flags, 0644);

    if (fd < 0) {
        // ENOENT without O_CREAT is a distinct, caller-actionable condition; with
        // O_CREAT it means a missing parent directory and is reported as IoError.
        if (errno == ENOENT && !create_if_missing) {
            return std::unexpected(
                FileError::NotFound(std::format("File not found: '{}'", path))
            );
        }
        return IoErrorFromErrno("Failed to open", path);
    }

    // Ownership of fd transfers to the returned PosixFile.
    return PosixFile(fd, std::move(path_str));
}

// ==============================================================================
// Read
// ==============================================================================

FileStatus PosixFile::Read(uint64_t offset, void* buf, size_t size) const {
    if (!IsOpen()) {
        return std::unexpected(FileError::Internal("Read called on closed file"));
    }

    ssize_t bytes_read = ::pread(fd_, buf, size, static_cast<off_t>(offset));

    if (bytes_read < 0) {
        return IoErrorFromErrno("Read failed", path_);
    }

    // Callers always request whole pages, so a short read means EOF inside an
    // expected page (truncation or corruption). Treated as an error, not retried.
    if (static_cast<size_t>(bytes_read) != size) {
        return std::unexpected(FileError::IoError(
            std::format("Short read: expected {} bytes, got {} from '{}'",
                        size, bytes_read, path_)
        ));
    }

    return {};
}

// ==============================================================================
// Write
// ==============================================================================

FileStatus PosixFile::Write(uint64_t offset, const void* buf, size_t size) {
    if (!IsOpen()) {
        return std::unexpected(FileError::Internal("Write called on closed file"));
    }

    // One pwrite() moves at most 0x7ffff000 bytes on Linux, and stops early on
    // a signal or when the disk or RLIMIT_FSIZE runs out. Loop until done: the
    // call that cannot progress then fails with the real errno (ENOSPC, EFBIG)
    // instead of a bare byte count. On failure the range may be partly written.
    // pwrite() past EOF extends the file; any gap reads back as zeros.
    const auto* p = static_cast<const char*>(buf);
    while (size > 0) {
        ssize_t n = ::pwrite(fd_, p, size, static_cast<off_t>(offset));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return IoErrorFromErrno("Write failed", path_);
        }
        if (n == 0) {  // Not expected for regular files; never spin on it
            return std::unexpected(FileError::IoError(std::format(
                "Write made no progress at offset {} in '{}'", offset, path_)));
        }
        p += n;
        offset += static_cast<uint64_t>(n);
        size -= static_cast<size_t>(n);
    }

    return {};
}

// ==============================================================================
// Sync
// ==============================================================================

FileStatus PosixFile::Sync() {
    if (!IsOpen()) {
        return std::unexpected(FileError::Internal("Sync called on closed file"));
    }

    // A failed fdatasync leaves the lost pages marked clean and reports the
    // error only once per open file description, so a retry can return 0
    // without the data being on disk. Once it fails, every later Sync() fails.
    if (sync_failed_) {
        return std::unexpected(FileError::IoError(std::format(
            "Sync failed earlier on '{}'; durability unknown", path_)));
    }

    // Flush file data and metadata needed to read it back, including file size.
    if (::fdatasync(fd_) == -1) {
        sync_failed_ = true;
        return IoErrorFromErrno("Sync failed", path_);
    }

    return {};
}

// ==============================================================================
// TryLockExclusive
// ==============================================================================

FileStatus PosixFile::TryLockExclusive() {
    if (!IsOpen()) {
        return std::unexpected(
            FileError::Internal("TryLockExclusive called on closed file"));
    }
    // Advisory, non-blocking lock guarding against multiple processes opening the
    // same database. flock() locks are per open file description, so a second
    // open() of the same path conflicts even within one process.
    if (::flock(fd_, LOCK_EX | LOCK_NB) < 0) {
        if (errno == EWOULDBLOCK) {
            return std::unexpected(FileError::Busy(std::format(
                "'{}' is locked by another process", path_)));
        }
        return IoErrorFromErrno("flock failed", path_);
    }
    // No explicit unlock: the lock dies with this open file description
    // (destructor, or move-assignment over this object), or with the process.
    return {};
}

// ==============================================================================
// Size
// ==============================================================================

// Logical size (st_size); includes sparse holes.

FileResult<uint64_t> PosixFile::Size() const {
    if (!IsOpen()) {
        return std::unexpected(FileError::Internal("Size called on closed file"));
    }

    struct stat file_stat;
    if (::fstat(fd_, &file_stat) < 0) {
        return IoErrorFromErrno("fstat failed", path_);
    }

    return static_cast<uint64_t>(file_stat.st_size);
}

// ==============================================================================
// Truncate
// ==============================================================================

FileStatus PosixFile::Truncate(uint64_t size) {
    if (!IsOpen()) {
        return std::unexpected(FileError::Internal("Truncate called on closed file"));
    }

    // Grow zero-fills (sparse on most filesystems); shrink discards the tail.
    if (::ftruncate(fd_, static_cast<off_t>(size)) < 0) {
        return IoErrorFromErrno("Truncate failed", path_);
    }

    return {};
}

// ==============================================================================
// Preallocate
// ==============================================================================

FileStatus PosixFile::Preallocate(uint64_t size) {
    if (!IsOpen()) {
        return std::unexpected(FileError::Internal("Preallocate called on closed file"));
    }

    // fallocate() rejects a zero length with EINVAL; reserving nothing succeeds.
    if (size == 0) {
        return {};
    }

    // KEEP_SIZE allocates blocks past EOF without touching st_size; already
    // allocated ranges are skipped, which makes repeat calls free.
    if (::fallocate(fd_, FALLOC_FL_KEEP_SIZE, 0, static_cast<off_t>(size)) < 0) {
        if (errno == EOPNOTSUPP || errno == ENOSYS) {
            return {};  // Filesystem can't reserve; writes still report ENOSPC
        }
        return IoErrorFromErrno("Preallocate failed", path_);
    }

    return {};
}

}  // namespace kvstore::storage
