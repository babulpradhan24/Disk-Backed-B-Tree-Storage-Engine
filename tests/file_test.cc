// ==============================================================================
// tests/file_test.cc - PosixFile smoke tests
// ==============================================================================
//
// Phase 0 smoke tests for the lowest storage layer: open/create semantics,
// positioned read/write round-trip, Size, and move-only ownership of the fd.
// Phase 1 (task 1.16) extends this file with short-read, truncate, and
// double-move coverage.
//
// ==============================================================================

#include <gtest/gtest.h>

#include <cstring>
#include <filesystem>
#include <string>

#include <csignal>

#include <sys/resource.h>
#include <sys/stat.h>

#include "kvstore/storage/file.h"
#include "fault_injection_env.h"

namespace kvstore::storage {
namespace {

namespace fs = std::filesystem;

class FileTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::path(::testing::TempDir()) / "kvstore_file_test";
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    [[nodiscard]] std::string FilePath(std::string_view name) const {
        return (dir_ / name).string();
    }

    fs::path dir_;
};

TEST_F(FileTest, OpenCreatesFileWhenAllowed) {
    auto result = PosixFile::Open(FilePath("new.db"), /*create_if_missing=*/true);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    EXPECT_TRUE(result->IsOpen());
    EXPECT_TRUE(fs::exists(FilePath("new.db")));
}

TEST_F(FileTest, OpenMissingFileFailsWithNotFound) {
    auto result = PosixFile::Open(FilePath("absent.db"), /*create_if_missing=*/false);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().kind, FileError::Kind::NotFound);
}

TEST_F(FileTest, WriteReadRoundTrip) {
    auto file = PosixFile::Open(FilePath("rt.db"), true).value();

    const std::string payload = "hello, pager";
    ASSERT_TRUE(file.Write(0, payload.data(), payload.size()).has_value());

    std::string buffer(payload.size(), '\0');
    ASSERT_TRUE(file.Read(0, buffer.data(), buffer.size()).has_value());
    EXPECT_EQ(buffer, payload);
}

TEST_F(FileTest, WriteAtOffsetExtendsFileAndSizeReflectsIt) {
    auto file = PosixFile::Open(FilePath("sz.db"), true).value();

    const char byte = 'x';
    ASSERT_TRUE(file.Write(4096, &byte, 1).has_value());

    auto size = file.Size();
    ASSERT_TRUE(size.has_value());
    EXPECT_EQ(*size, 4097u);
}

TEST_F(FileTest, MoveTransfersOwnership) {
    auto a = PosixFile::Open(FilePath("mv.db"), true).value();
    ASSERT_TRUE(a.IsOpen());

    PosixFile b = std::move(a);
    EXPECT_TRUE(b.IsOpen());
    EXPECT_FALSE(a.IsOpen());  // NOLINT(bugprone-use-after-move): moved-from state is spec'd

    // The moved-to object still works.
    const char byte = 'y';
    EXPECT_TRUE(b.Write(0, &byte, 1).has_value());
}

TEST_F(FileTest, ShortReadAtEofIsIoError) {
    auto file = PosixFile::Open(FilePath("short.db"), true).value();
    const std::string payload = "abc";
    ASSERT_TRUE(file.Write(0, payload.data(), payload.size()).has_value());

    char buffer[16];
    auto result = file.Read(0, buffer, sizeof(buffer));  // Only 3 bytes exist
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().kind, FileError::Kind::IoError);
}

// Under RLIMIT_FSIZE the kernel cuts a pwrite at the limit and returns a
// partial count; the next call fails with EFBIG. Write() must continue past
// the partial count and report the real errno, not a bare "Short write".
TEST_F(FileTest, PartialWriteContinuesAndReportsErrno) {
    auto file = PosixFile::Open(FilePath("fsize.db"), true).value();

    struct rlimit old_limit {};
    ASSERT_EQ(::getrlimit(RLIMIT_FSIZE, &old_limit), 0);
    struct rlimit low = old_limit;
    low.rlim_cur = 4096;
    ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &low), 0);
    auto old_handler = std::signal(SIGXFSZ, SIG_IGN);  // Default action kills us

    const std::string data(8192, 'w');
    auto result = file.Write(0, data.data(), data.size());

    // Restore before any assertion so a failure can't leak the limit.
    std::signal(SIGXFSZ, old_handler);
    ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &old_limit), 0);

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().kind, FileError::Kind::IoError);
    EXPECT_NE(result.error().message.find("too large"), std::string::npos)  // EFBIG
        << result.error().message;
    EXPECT_EQ(file.Size().value(), 4096u);  // The partial first call landed
}

TEST_F(FileTest, TruncateShrinksAndExtends) {
    auto file = PosixFile::Open(FilePath("tr.db"), true).value();
    const std::string payload = "0123456789";
    ASSERT_TRUE(file.Write(0, payload.data(), payload.size()).has_value());

    ASSERT_TRUE(file.Truncate(4).has_value());
    EXPECT_EQ(file.Size().value(), 4u);

    // Extending zero-fills the new bytes.
    ASSERT_TRUE(file.Truncate(8).has_value());
    EXPECT_EQ(file.Size().value(), 8u);
    char buffer[8];
    ASSERT_TRUE(file.Read(0, buffer, sizeof(buffer)).has_value());
    EXPECT_EQ(std::string_view(buffer, 4), "0123");
    EXPECT_EQ(std::string_view(buffer + 4, 4), std::string_view("\0\0\0\0", 4));
}

// Bytes the filesystem has actually allocated, as opposed to st_size.
[[nodiscard]] uint64_t AllocatedBytes(const std::string& path) {
    struct stat st {};
    EXPECT_EQ(::stat(path.c_str(), &st), 0);
    return static_cast<uint64_t>(st.st_blocks) * 512;
}

TEST_F(FileTest, PreallocateReservesWithoutGrowing) {
    auto file = PosixFile::Open(FilePath("pa.db"), true).value();
    ASSERT_TRUE(file.Preallocate(1 << 20).has_value());
    EXPECT_EQ(file.Size().value(), 0u);  // WAL reader must not see a zero tail
    EXPECT_GE(AllocatedBytes(FilePath("pa.db")), 1u << 20);
}

TEST_F(FileTest, PreallocateIsIdempotent) {
    auto file = PosixFile::Open(FilePath("pi.db"), true).value();
    ASSERT_TRUE(file.Preallocate(1 << 20).has_value());
    const uint64_t first = AllocatedBytes(FilePath("pi.db"));
    ASSERT_TRUE(file.Preallocate(1 << 20).has_value());
    EXPECT_EQ(AllocatedBytes(FilePath("pi.db")), first);
}

TEST_F(FileTest, PreallocateImpossibleSizeFails) {
    auto file = PosixFile::Open(FilePath("pf.db"), true).value();
    auto result = file.Preallocate(uint64_t{1} << 50);  // 1 PiB
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().kind, FileError::Kind::IoError);
}

TEST_F(FileTest, PreallocateZeroIsNoOp) {
    auto file = PosixFile::Open(FilePath("pz.db"), true).value();
    EXPECT_TRUE(file.Preallocate(0).has_value());
}

// fdatasync on a character device fails with EINVAL, a real failure without
// a faulty disk. The second Sync() must fail without calling fdatasync again
// ("earlier" message), and a move must carry that state.
TEST_F(FileTest, SyncFailureIsSticky) {
    auto opened = PosixFile::Open("/dev/full", /*create_if_missing=*/false);
    if (!opened) GTEST_SKIP() << "/dev/full unavailable";
    PosixFile file = std::move(*opened);

    auto first = file.Sync();
    ASSERT_FALSE(first.has_value());
    EXPECT_EQ(first.error().kind, FileError::Kind::IoError);

    PosixFile moved = std::move(file);
    auto second = moved.Sync();
    ASSERT_FALSE(second.has_value());
    EXPECT_NE(second.error().message.find("earlier"), std::string::npos)
        << second.error().message;
}

TEST_F(FileTest, PreallocateOnClosedFileIsInternal) {
    PosixFile file;
    auto result = file.Preallocate(4096);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().kind, FileError::Kind::InternalError);
}

TEST_F(FileTest, InjectedPreallocateFailureIsIoError) {
    test::FaultInjectionEnv env;
    auto file = env.OpenFile(FilePath("inj.db"), true).value();
    env.FailPreallocate(true);
    auto result = file->Preallocate(4096);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().kind, FileError::Kind::IoError);
    env.FailPreallocate(false);
    EXPECT_TRUE(file->Preallocate(4096).has_value());
}

TEST_F(FileTest, MoveAssignmentTransfersOwnership) {
    auto a = PosixFile::Open(FilePath("mva.db"), true).value();
    auto b = PosixFile::Open(FilePath("mvb.db"), true).value();

    b = std::move(a);  // b's original fd is closed, b now owns a's fd
    EXPECT_TRUE(b.IsOpen());
    EXPECT_FALSE(a.IsOpen());  // NOLINT(bugprone-use-after-move): moved-from state is spec'd

    const char byte = 'z';
    EXPECT_TRUE(b.Write(0, &byte, 1).has_value());
}

// Phase 4 (task 4.9): fault injection for crash tests. The (n+1)th write
// after arming persists only half its bytes and reports IoError - a torn
// write, exactly what a power cut mid-pwrite leaves behind.
TEST_F(FileTest, FailAfterNWritesTearsTheFailingWrite) {
    test::FaultInjectionEnv env;
    auto file = env.OpenFile(FilePath("fault.db"), true).value();

    env.FailAfterNWrites(1);
    const std::string first = "first-write";
    ASSERT_TRUE(file->Write(0, first.data(), first.size()).has_value());

    const std::string second = "second-write";
    auto result = file->Write(100, second.data(), second.size());
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().kind, FileError::Kind::IoError);

    // Further writes keep failing until the hook is cleared.
    auto still_failing = file->Write(0, first.data(), first.size());
    EXPECT_FALSE(still_failing.has_value());

    env.ClearWriteFailure();

    // The failing write tore: exactly half its bytes reached the file.
    EXPECT_EQ(file->Size().value(), 100 + second.size() / 2);

    // Disarmed: writes work again.
    EXPECT_TRUE(file->Write(0, first.data(), first.size()).has_value());
}

// Faults are per Env: a file from the default Env is never affected.
TEST_F(FileTest, FaultsDoNotLeakOutsideTheirEnv) {
    test::FaultInjectionEnv env;
    env.FailAfterNWrites(0);
    auto plain = PosixFile::Open(FilePath("plain.db"), true).value();
    const std::string data = "unaffected";
    EXPECT_TRUE(plain.Write(0, data.data(), data.size()).has_value());
}

TEST_F(FileTest, SyncIncrementsEnvSyncCounter) {
    test::FaultInjectionEnv env;
    auto file = env.OpenFile(FilePath("sync.db"), true).value();
    ASSERT_TRUE(file->Sync().has_value());
    EXPECT_EQ(env.syncs(), 1u);
}

}  // namespace
}  // namespace kvstore::storage
