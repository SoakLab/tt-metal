// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/drisc_service/seat_lock.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef IGNORE  // winbase.h macro; collides with umd TopologyDiscoveryOptions::Action::IGNORE
#undef STRICT  // windef.h macro; collides with umd IoOrdering::STRICT
#undef ERROR  // wingdi.h macro; collides with umd DmaTransferState::ERROR

#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>

#include <filesystem>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <tt_stl/assert.hpp>

namespace tt::tt_metal::internal::drisc_service {

namespace {

#ifdef _WIN32

// Windows has no flock and no POSIX file modes. The files live in the user's own temporary folder, so the seats keep
// the processes of one user apart; the driver keeps other users off a card that is in use.
constexpr int LOCK_SH = 1;
constexpr int LOCK_EX = 2;
constexpr int LOCK_NB = 4;

int close(int fd) { return ::_close(fd); }

std::string seat_file(const SeatId& seat, const char* ext) {
    const char* env = std::getenv("TT_DRISC_SEAT_LOCK_DIR");
    const std::filesystem::path dir = (env != nullptr && *env != '\0')
                                          ? std::filesystem::path(env)
                                          : std::filesystem::temp_directory_path() / "tt-drisc-seats";
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    TT_FATAL(
        !error,
        "drisc_service: cannot create seat lock dir {} ({}); set TT_DRISC_SEAT_LOCK_DIR to a writable directory",
        dir.string(),
        error.message());
    return (dir / fmt::format("seat-{}-{}-{}.{}", seat.asic_id, seat.noc0_x, seat.noc0_y, ext)).string();
}

// `flags` says how the caller uses the file; opened for both, one mode serves every use.
int open_seat_file(const std::string& path, int /*flags*/) {
    int fd = -1;
    const int error = ::_sopen_s(
        &fd, path.c_str(), _O_RDWR | _O_CREAT | _O_BINARY | _O_NOINHERIT, _SH_DENYNO, _S_IREAD | _S_IWRITE);
    TT_FATAL(error == 0, "drisc_service: cannot open seat file {} ({})", path, std::strerror(error));
    return fd;
}

// The locked byte lies past the end of the file, so a lock never blocks reading or writing what the file holds.
OVERLAPPED locked_byte() {
    OVERLAPPED at{};
    at.OffsetHigh = 1;
    return at;
}

// flock for one handle: 0, or -1 with errno EWOULDBLOCK on contention. LOCK_SH on a handle that holds LOCK_EX turns the
// lock into a shared one. Windows lets the owner add the shared lock first, and the next unlock drops the exclusive
// one, so nobody can take the file in between.
int flock(int fd, int operation) {
    const auto file = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    OVERLAPPED at = locked_byte();
    const DWORD exclusive = (operation & LOCK_EX) != 0 ? LOCKFILE_EXCLUSIVE_LOCK : 0;
    if (::LockFileEx(file, LOCKFILE_FAIL_IMMEDIATELY | exclusive, 0, 1, 0, &at) != 0) {
        return 0;
    }
    const DWORD error = ::GetLastError();
    errno = (error == ERROR_LOCK_VIOLATION || error == ERROR_IO_PENDING) ? EWOULDBLOCK : EIO;
    return -1;
}

int downgrade_to_shared(int fd) {
    if (flock(fd, LOCK_SH | LOCK_NB) != 0) {
        return -1;
    }
    OVERLAPPED at = locked_byte();
    return ::UnlockFileEx(reinterpret_cast<HANDLE>(::_get_osfhandle(fd)), 0, 1, 0, &at) != 0 ? 0 : -1;
}

using ssize_t = std::ptrdiff_t;

ssize_t pread(int fd, void* data, size_t size, long offset) {
    return ::_lseek(fd, offset, SEEK_SET) < 0 ? -1 : ::_read(fd, data, static_cast<unsigned>(size));
}

ssize_t pwrite(int fd, const void* data, size_t size, long offset) {
    return ::_lseek(fd, offset, SEEK_SET) < 0 ? -1 : ::_write(fd, data, static_cast<unsigned>(size));
}

#else

// Creates `dir` with mode 01777 when missing. Shared between users, it gets its mode from chmod after it is created:
// chmod ignores the umask, and changing the umask instead would change it for every thread of the process. A process
// that dies between the two calls leaves it with the umask's mode, closed to other users until it is deleted.
void create_dir(const std::string& dir) {
    if (::mkdir(dir.c_str(), 01777) != 0) {
        TT_FATAL(
            errno == EEXIST,
            "drisc_service: cannot create seat lock dir {} ({}); set TT_DRISC_SEAT_LOCK_DIR to a writable directory",
            dir,
            std::strerror(errno));
        return;
    }
    TT_FATAL(::chmod(dir.c_str(), 01777) == 0, "drisc_service: cannot chmod {} ({})", dir, std::strerror(errno));
}

// Creates the lock dir when missing and returns the seat's file with extension `ext`.
std::string seat_file(const SeatId& seat, const char* ext) {
    const char* env = std::getenv("TT_DRISC_SEAT_LOCK_DIR");
    const std::string dir = (env != nullptr && *env != '\0') ? env : "/dev/shm/tt-drisc-seats";
    create_dir(dir);
    return fmt::format("{}/seat-{}-{}-{}.{}", dir, seat.asic_id, seat.noc0_x, seat.noc0_y, ext);
}

// Opens `path` with `flags`, creating it with mode 0666 when missing, set the way create_dir sets the dir's. Never
// follows a symlink: whoever owns the dir could point a seat file at a file the caller can write. An existing file is
// opened without O_CREAT, which fs.protected_regular refuses in a sticky dir for a file another user owns.
int open_seat_file(const std::string& path, int flags) {
    while (true) {
        int fd = ::open(path.c_str(), flags | O_CLOEXEC | O_NOFOLLOW);
        if (fd >= 0) {
            return fd;
        }
        const int err = errno;
        TT_FATAL(err != ELOOP, "drisc_service: seat file {} is a symlink", path);
        TT_FATAL(
            err == ENOENT,
            "drisc_service: cannot open seat file {} ({}); if it is not mode 0666, delete it",
            path,
            std::strerror(err));
        fd = ::open(path.c_str(), flags | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0666);
        if (fd < 0 && errno == EEXIST) {
            continue;
        }
        TT_FATAL(
            fd >= 0,
            "drisc_service: cannot create seat file {} ({}); if its dir is not mode 1777, delete the dir",
            path,
            std::strerror(errno));
        if (::fchmod(fd, 0666) != 0) {
            const int chmod_err = errno;
            ::close(fd);
            TT_THROW("drisc_service: cannot chmod {} ({})", path, std::strerror(chmod_err));
        }
        return fd;
    }
}

int downgrade_to_shared(int fd) { return ::flock(fd, LOCK_SH | LOCK_NB); }

#endif

// An open seat file, closed (dropping any flock taken through it) unless release()d.
class SeatFile {
public:
    explicit SeatFile(const std::string& path, int flags) : fd_(open_seat_file(path, flags)) {}
    ~SeatFile() {
        if (fd_ >= 0) {
            close(fd_);
        }
    }
    SeatFile(const SeatFile&) = delete;
    SeatFile& operator=(const SeatFile&) = delete;
    int get() const { return fd_; }
    int release() { return std::exchange(fd_, -1); }

private:
    int fd_;
};

// False on contention.
bool try_flock(int fd, int operation, const std::string& path) {
    if (flock(fd, operation | LOCK_NB) == 0) {
        return true;
    }
    TT_FATAL(errno == EWOULDBLOCK, "drisc_service: cannot lock seat file {} ({})", path, std::strerror(errno));
    return false;
}

}  // namespace

std::optional<SeatLock> SeatLock::try_acquire_exclusive(const SeatId& seat) {
    const std::string path = seat_file(seat, "lock");
    // A client holds the gate across its LOCK_EX to LOCK_SH downgrade, when the lock alone looks free.
    const std::string gate_path = seat_file(seat, "gate");
    const SeatFile gate(gate_path, O_RDONLY);
    if (!try_flock(gate.get(), LOCK_EX, gate_path)) {
        return std::nullopt;
    }
    SeatFile file(path, O_RDONLY);
    if (!try_flock(file.get(), LOCK_EX, path)) {
        return std::nullopt;
    }
    return SeatLock(file.release(), Kind::exclusive);
}

std::optional<SeatLock> SeatLock::try_acquire_client(const SeatId& seat) {
    const std::string path = seat_file(seat, "lock");
    SeatFile file(path, O_RDONLY);
    if (try_flock(file.get(), LOCK_EX, path)) {
        return SeatLock(file.release(), Kind::sole_client);
    }
    if (try_flock(file.get(), LOCK_SH, path)) {
        return SeatLock(file.release(), Kind::shared_client);
    }
    return std::nullopt;
}

void SeatLock::share() {
    TT_FATAL(kind_ != Kind::exclusive, "drisc_service: an exclusive seat lock cannot be shared");
    if (kind_ == Kind::shared_client) {
        return;
    }
    if (downgrade_to_shared(fd_) != 0) {
        const int err = errno;
        close(fd_);
        fd_ = -1;
        TT_THROW("drisc_service: lost the DRISC seat to an exclusive owner while sharing it ({})", std::strerror(err));
    }
    kind_ = Kind::shared_client;
}

SeatLock::~SeatLock() {
    if (fd_ >= 0) {
        close(fd_);
    }
}

SeatLock::SeatLock(SeatLock&& other) noexcept : fd_(std::exchange(other.fd_, -1)), kind_(other.kind_) {}

SeatLock& SeatLock::operator=(SeatLock&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) {
            close(fd_);
        }
        fd_ = std::exchange(other.fd_, -1);
        kind_ = other.kind_;
    }
    return *this;
}

SeatGate::SeatGate(const SeatId& seat, std::chrono::milliseconds timeout) : gen_path_(seat_file(seat, "gen")) {
    const std::string path = seat_file(seat, "gate");
    SeatFile file(path, O_RDONLY);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!try_flock(file.get(), LOCK_EX, path)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            TT_THROW("drisc_service: timed out after {} ms waiting for {}", timeout.count(), path);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    fd_ = file.release();
}

SeatGate::~SeatGate() { close(fd_); }

uint32_t SeatGate::next_gen(uint32_t max) {
    const int fd = open_seat_file(gen_path_, O_RDWR);
    uint32_t last = 0;
    const ssize_t got = pread(fd, &last, sizeof(last), 0);
    const uint32_t gen = (got == sizeof(last) && last < max) ? last + 1 : 1;
    const ssize_t put = got < 0 ? -1 : pwrite(fd, &gen, sizeof(gen), 0);
    const int err = errno;
    close(fd);
    TT_FATAL(put == sizeof(gen), "drisc_service: cannot update seat file {} ({})", gen_path_, std::strerror(err));
    return gen;
}

}  // namespace tt::tt_metal::internal::drisc_service
