// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tensor/flatbuffer/tensor_file_layout.hpp"

#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>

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

#include <io.h>
#include <process.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <fmt/format.h>

#include <tt_stl/assert.hpp>
#include <tt_stl/cleanup.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/utils/math.hpp>

namespace ttnn {
namespace {

void safe_fwrite_bytes(const void* buffer, size_t bytes, FILE* file, std::string_view filename, std::string_view what) {
    TT_FATAL(bytes > 0, "Expected to write > 0 bytes to file");

    // Use byte-wise fwrite so we can detect partial writes
    const size_t written = fwrite(buffer, /*size=*/1, /*count=*/bytes, file);
    TT_FATAL(
        written == bytes,
        "Failed to write {} to \"{}\": wrote {}/{} bytes (ferror={}, errno={} \"{}\")",
        what,
        filename,
        written,
        bytes,
        ferror(file),
        errno,
        strerror(errno));
}

// Zero-fills `bytes` bytes. Aligning to `kTensorDataAlignment` never needs more than that many bytes of padding.
void write_padding(size_t bytes, FILE* file, std::string_view filename) {
    if (bytes == 0) {
        return;
    }
    static constexpr std::array<std::byte, kTensorDataAlignment> zeros{};
    TT_FATAL(bytes < zeros.size(), "Padding of {} bytes exceeds the {}-byte alignment", bytes, zeros.size());
    safe_fwrite_bytes(zeros.data(), bytes, file, filename, "padding");
}

void write_tensor_contents(
    FILE* file,
    std::string_view file_name,
    const flatbuffers::FlatBufferBuilder& builder,
    ttsl::Span<const SerializedTensorBuffer> buffers) {
    // Pad the header so the data region starts on `kTensorDataAlignment`. The padding is counted in `header_size`,
    // so a reader that only knows about the 8-byte minimum still finds the data region where it expects it.
    const uint64_t flatbuffer_size = builder.GetSize();
    const uint64_t header_size = tt::align(sizeof(uint64_t) + flatbuffer_size, kTensorDataAlignment) - sizeof(uint64_t);

    safe_fwrite_bytes(&header_size, sizeof(header_size), file, file_name, "tensor header size");
    safe_fwrite_bytes(builder.GetBufferPointer(), flatbuffer_size, file, file_name, "tensor header");
    write_padding(header_size - flatbuffer_size, file, file_name);

    // Offset, relative to the start of the data region, one past the last buffer written so far.
    uint64_t data_region_end = 0;
    for (const auto& [buffer, offset] : buffers) {
        auto buffer_view = buffer.view_bytes();
        TT_FATAL(!buffer_view.empty(), "Unexpected empty buffer during tensor serialization");
        TT_FATAL(
            offset >= data_region_end,
            "Shard buffer offset {} overlaps the preceding buffer, which ends at {}",
            offset,
            data_region_end);
        write_padding(offset - data_region_end, file, file_name);
        safe_fwrite_bytes(buffer_view.data(), buffer_view.size(), file, file_name, "tensor data");
        data_region_end = offset + buffer_view.size();
    }
}

// Distinguishes temporary files written by different threads of one process.
uint64_t next_temp_file_id() {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

// A file created next to the file it will replace, open for writing.
struct SiblingFile {
    int fd = -1;
    std::string path;
};

// Creates a new file in the directory of `path`, named `<path>.tmp.<pid>.<n>`.
//
// The file is created exclusively: containers sharing one cache can share a pid, so the name alone is not unique. When
// `path` exists, the file gets exactly its permission bits, so replacing a shared cache file neither widens nor
// narrows access to it; otherwise it is created 0666 under the umask, as fopen would create `path`. A writer killed
// outright leaves this file behind; its name does not end in .tensorbin, so cache listings that glob for tensorbins
// never pick it up.
#ifdef _WIN32
// Windows: no permission bits beyond read-only to carry over and no fchmod, so the file is created
// writable for its owner like fopen would; _O_NOINHERIT is the analogue of O_CLOEXEC, and _O_BINARY
// keeps the CRT from translating newlines in the tensor data.
SiblingFile create_sibling_file(const std::string& path) {
    while (true) {
        SiblingFile sibling{.path = fmt::format("{}.tmp.{}.{}", path, ::_getpid(), next_temp_file_id())};
        sibling.fd = ::_open(
            sibling.path.c_str(),
            _O_WRONLY | _O_CREAT | _O_EXCL | _O_NOINHERIT | _O_BINARY,
            _S_IREAD | _S_IWRITE);
        if (sibling.fd == -1) {
            TT_FATAL(
                errno == EEXIST,
                "Cannot create a temporary file next to \"{}\": errno={} \"{}\"",
                path,
                errno,
                strerror(errno));
            continue;
        }
        return sibling;
    }
}

int close_fd(int fd) { return ::_close(fd); }
int unlink_path(const char* path) { return ::_unlink(path); }
FILE* fdopen_write(int fd) { return ::_fdopen(fd, "wb"); }

// rename() never replaces an existing file on Windows. MoveFileEx(MOVEFILE_REPLACE_EXISTING) is the
// atomic same-volume replace; it fails (sharing violation) while another handle or mapping still holds
// the destination open, e.g. a tensor of this process still loaded from it.
bool replace_file(const std::string& from, const std::string& to) {
    if (MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return true;
    }
    const DWORD error = GetLastError();
    errno = (error == ERROR_ACCESS_DENIED || error == ERROR_SHARING_VIOLATION) ? EACCES : EIO;
    return false;
}
#else
SiblingFile create_sibling_file(const std::string& path) {
    struct stat path_stat{};
    const bool path_exists = stat(path.c_str(), &path_stat) == 0;
    const mode_t mode = path_exists ? (path_stat.st_mode & 0777) : 0666;
    while (true) {
        SiblingFile sibling{.path = fmt::format("{}.tmp.{}.{}", path, getpid(), next_temp_file_id())};
        sibling.fd = open(sibling.path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode);
        if (sibling.fd == -1) {
            TT_FATAL(
                errno == EEXIST,
                "Cannot create a temporary file next to \"{}\": errno={} \"{}\"",
                path,
                errno,
                strerror(errno));
            continue;
        }
        // open() applies the umask to `mode`.
        if (path_exists && fchmod(sibling.fd, mode) != 0) {
            const int fchmod_errno = errno;
            close(sibling.fd);
            unlink(sibling.path.c_str());
            TT_THROW(
                "Cannot set the permissions of a temporary file next to \"{}\": errno={} \"{}\"",
                path,
                fchmod_errno,
                strerror(fchmod_errno));
        }
        return sibling;
    }
}

int close_fd(int fd) { return close(fd); }
int unlink_path(const char* path) { return unlink(path); }
FILE* fdopen_write(int fd) { return fdopen(fd, "wb"); }
bool replace_file(const std::string& from, const std::string& to) { return rename(from.c_str(), to.c_str()) == 0; }
#endif

}  // namespace

void write_tensor_file(
    const std::string& file_name,
    const flatbuffers::FlatBufferBuilder& builder,
    ttsl::Span<const SerializedTensorBuffer> buffers) {
    SiblingFile temp = create_sibling_file(file_name);
    auto remove_temp_file = ttsl::make_cleanup([&temp]() { unlink_path(temp.path.c_str()); });

    auto close_file = [](FILE* file) { fclose(file); };
    std::unique_ptr<FILE, decltype(close_file)> file(fdopen_write(temp.fd));
    if (file == nullptr) {
        const int fdopen_errno = errno;
        close_fd(temp.fd);
        TT_THROW(
            "Cannot open a temporary file next to \"{}\" for writing: errno={} \"{}\"",
            file_name,
            fdopen_errno,
            strerror(fdopen_errno));
    }

    write_tensor_contents(file.get(), file_name, builder, buffers);
    // Close before publishing: a deferred write error (ENOSPC, a network file system) surfaces at fclose, and only a
    // fully written file may be renamed into place.
    TT_FATAL(fclose(file.release()) == 0, "Failed to write \"{}\": errno={} \"{}\"", file_name, errno, strerror(errno));
    TT_FATAL(
        replace_file(temp.path, file_name),
        "Failed to rename \"{}\" to \"{}\": errno={} \"{}\"",
        temp.path,
        file_name,
        errno,
        strerror(errno));
    std::move(remove_temp_file).cancel();
}

#ifdef _WIN32
// Windows: a read-only view of a file mapping created on the descriptor's handle. The view keeps the
// mapping alive, so both the mapping handle here and the caller's descriptor can be closed once it is
// mapped. Views are always shared with the file (there is no MAP_PRIVATE choice to fall back to).
std::shared_ptr<void> map_tensor_file(int fd, size_t file_size, std::string_view file_name) {
    const auto file_handle = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    TT_FATAL(file_handle != INVALID_HANDLE_VALUE, "Invalid descriptor for tensor file \"{}\"", file_name);
    HANDLE mapping = CreateFileMappingA(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
    TT_FATAL(
        mapping != nullptr,
        "Failed to map file \"{}\": CreateFileMapping error {}",
        file_name,
        static_cast<unsigned>(GetLastError()));
    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, file_size);
    const DWORD view_error = GetLastError();
    CloseHandle(mapping);
    TT_FATAL(
        view != nullptr, "Failed to map file \"{}\": MapViewOfFile error {}", file_name, static_cast<unsigned>(view_error));
    return std::shared_ptr<void>(view, [](void* addr) { UnmapViewOfFile(addr); });
}
#else
std::shared_ptr<void> map_tensor_file(int fd, size_t file_size, std::string_view file_name) {
    void* mapping = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        const int shared_errno = errno;
        mapping = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        TT_FATAL(
            mapping != MAP_FAILED,
            "Failed to mmap file \"{}\": MAP_SHARED failed with \"{}\", MAP_PRIVATE with \"{}\"",
            file_name,
            strerror(shared_errno),
            strerror(errno));
        // Once per process: a model loads many tensor files from one filesystem, and they all fall back alike.
        static std::once_flag private_mapping_warned;
        std::call_once(private_mapping_warned, [&] {
            log_warning(
                tt::LogMetal,
                "Mapped \"{}\" MAP_PRIVATE because MAP_SHARED failed with \"{}\". Uploading a tensor loaded from a "
                "privately mapped file through pinned memory first copies every page of it into anonymous memory, "
                "which is slow and doubles its resident memory. Reported for the first such file only.",
                file_name,
                strerror(shared_errno));
        });
    }
    return std::shared_ptr<void>(mapping, [file_size](void* addr) { munmap(addr, file_size); });
}
#endif

}  // namespace ttnn
