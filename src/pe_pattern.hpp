// Unique executable-section byte pattern scanner for PE images.
// SPDX-License-Identifier: MIT

#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace erdlss {

// SEH-guarded memory copy for reading/writing live game process structures safely.
inline bool GuardedCopy(void* dst, const void* src, size_t size) {
  __try {
    std::memcpy(dst, src, size);
    return true;
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    return false;
  }
}

// Scans all executable sections of the PE image at `base` for a unique match of `pattern` (length `len`,
// where `wildcard[k]` skips byte `k`; `wildcard` may be null for an exact byte match). Returns 0 if not found
// or if more than one match exists.
inline uintptr_t FindUniqueExecPattern(const uint8_t* base, const uint8_t* pattern, const bool* wildcard, size_t len) {
  if (base == nullptr || pattern == nullptr || len < 2) return 0;
  const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0;
  const auto* const nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
  if (nt->Signature != IMAGE_NT_SIGNATURE) return 0;
  const IMAGE_SECTION_HEADER* section = IMAGE_FIRST_SECTION(nt);

  const bool w0 = wildcard != nullptr && wildcard[0];
  const bool w1 = wildcard != nullptr && wildcard[1];
  uintptr_t found = 0;
  for (WORD s = 0; s < nt->FileHeader.NumberOfSections; ++s, ++section) {
    if ((section->Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
    const uint32_t size = section->Misc.VirtualSize != 0 ? section->Misc.VirtualSize : section->SizeOfRawData;
    if (size < len) continue;
    const uint8_t* const begin = base + section->VirtualAddress;
    const size_t limit = static_cast<size_t>(size) - len;
    for (size_t i = 0; i <= limit; ++i) {
      if ((!w0 && begin[i] != pattern[0]) || (!w1 && begin[i + 1] != pattern[1])) continue;
      bool match = true;
      for (size_t k = 2; k < len && match; ++k)
        match = (wildcard != nullptr && wildcard[k]) || begin[i + k] == pattern[k];
      if (!match) continue;
      if (found != 0) return 0;  // ambiguous pattern: refuse to hook
      found = reinterpret_cast<uintptr_t>(begin + i);
    }
  }
  return found;
}

}  // namespace erdlss
