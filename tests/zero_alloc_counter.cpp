// Counting operator new/delete replacements. These are the standard
// replaceable allocation functions (one definition, not inline) shared by
// every zero-alloc test in the binary.
#include "zero_alloc_counter.hpp"

#include <cstdlib>
#include <new>

thread_local std::uint64_t t_alloc_count = 0;

void* operator new(std::size_t size) {
    ++t_alloc_count;
    if (void* p = std::malloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    ++t_alloc_count;
    if (void* p = std::malloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    return std::malloc(size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    return std::malloc(size);
}

void* operator new(std::size_t size, std::align_val_t al) {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new[](std::size_t size, std::align_val_t al) {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new(std::size_t size, std::align_val_t al,
                   const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        return nullptr;
    }
    return p;
}

void* operator new[](std::size_t size, std::align_val_t al,
                     const std::nothrow_t&) noexcept {
    ++t_alloc_count;
    void* p = nullptr;
    if (posix_memalign(&p, static_cast<std::size_t>(al), size) != 0) {
        return nullptr;
    }
    return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    std::free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
    std::free(p);
}
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
