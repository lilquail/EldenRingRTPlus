// Surgical CPU optimization hooks for Elden Ring engine hotspots.
// SPDX-License-Identifier: MIT

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "er_cpu_opt.hpp"

#include <MinHook.h>
#include <windows.h>

#include <algorithm>
#include <cstdio>

#include "pe_pattern.hpp"

namespace erdlss {
namespace {

using RunListJobsFn = void(__fastcall*)(void* self, const ErCpuOpt::ListCtx* list, void** ctx_arg, long* counter);

// Unique 96-byte signature for ER's parallel linked-list job worker (0x141aaee90 in eldenring.exe 2.7.2.0):
//   mov [rsp+8], rbx; mov [rsp+0x10], rsi; mov [rsp+0x18], r8; push rdi; sub rsp, 0x20
//   mov rsi, [rdx+0x18]; mov rcx, r9; mov rdi, r9; mov rbx, rdx; call rel32 (atomic_fetch_add_1)
//   movsxd r8, eax; cmp r8, rsi; jae +0x42; nop
//   mov rcx, [rbx+0x10]; mov rcx, [rcx]; test r8d, r8d; je +0x0d; mov eax, r8d; nop
//   mov rcx, [rcx]; sub rax, 1; jne -9
//   mov rcx, [rcx+0x50]; test rcx, rcx; je +0x2e
//   mov rdx, [rsp+0x40]; mov rax, [rcx]; mov rdx, [rdx]; call [rax+0x10]
// Verifies every container/node/vtable offset (+0x10, +0x18, +0x00, +0x50, +0x10) before hooking.
constexpr uint8_t kParallelListJobPattern[] = {
    0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x4C, 0x89, 0x44, 0x24, 0x18, 0x57,
    0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x72, 0x18, 0x49, 0x8B, 0xC9, 0x49, 0x8B, 0xF9, 0x48, 0x8B,
    0xDA, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x4C, 0x63, 0xC0, 0x4C, 0x3B, 0xC6, 0x73, 0x42, 0x66, 0x90,
    0x48, 0x8B, 0x4B, 0x10, 0x48, 0x8B, 0x09, 0x45, 0x85, 0xC0, 0x74, 0x0D, 0x41, 0x8B, 0xC0, 0x90,
    0x48, 0x8B, 0x09, 0x48, 0x83, 0xE8, 0x01, 0x75, 0xF7, 0x48, 0x8B, 0x49, 0x50, 0x48, 0x85, 0xC9,
    0x74, 0x2E, 0x48, 0x8B, 0x54, 0x24, 0x40, 0x48, 0x8B, 0x01, 0x48, 0x8B, 0x12, 0xFF, 0x50, 0x10,
};
constexpr bool kParallelListJobWildcard[] = {
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, true,  true,  true,  true,  false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
};
static_assert(sizeof(kParallelListJobPattern) == sizeof(kParallelListJobWildcard));

RunListJobsFn g_orig_run_list_jobs = nullptr;
std::atomic<bool> g_enabled{true};
std::atomic<uint64_t> g_calls{0};
std::atomic<uint64_t> g_jobs{0};
std::atomic<uint64_t> g_hops_saved{0};

}  // namespace

uintptr_t ErCpuOpt::FindParallelListJobTarget(const uint8_t* module) {
  if (module == nullptr) module = reinterpret_cast<const uint8_t*>(GetModuleHandleW(nullptr));
  return FindUniqueExecPattern(module, kParallelListJobPattern, kParallelListJobWildcard, sizeof(kParallelListJobPattern));
}

bool ErCpuOpt::Install(bool initially_enabled, const uint8_t* module) {
  const uintptr_t target = FindParallelListJobTarget(module);
  if (target == 0) {
    status_ = "parallel job-list pattern not found";
    return false;
  }
  return InstallAt(target, initially_enabled);
}

bool ErCpuOpt::InstallAt(uintptr_t target, bool initially_enabled) {
  if (installed_.load(std::memory_order_acquire)) return true;
  if (target == 0) {
    status_ = "null target";
    return false;
  }
  g_enabled.store(initially_enabled, std::memory_order_release);
  const MH_STATUS init = MH_Initialize();
  if (init != MH_OK && init != MH_ERROR_ALREADY_INITIALIZED) {
    status_ = "MH_Initialize failed";
    return false;
  }
  void* const fn = reinterpret_cast<void*>(target);
  void* orig = nullptr;
  if (MH_CreateHook(fn, reinterpret_cast<void*>(&DetourRunListJobs), &orig) != MH_OK) {
    status_ = "MH_CreateHook failed";
    return false;
  }
  g_orig_run_list_jobs = reinterpret_cast<RunListJobsFn>(orig);
  if (MH_EnableHook(fn) != MH_OK) {
    MH_RemoveHook(fn);
    g_orig_run_list_jobs = nullptr;
    status_ = "MH_EnableHook failed";
    return false;
  }
  target_ = fn;
  installed_.store(true, std::memory_order_release);
  char buf[96];
  std::snprintf(buf, sizeof(buf), "hooked parallel job list at 0x%llX (%s)",
                static_cast<unsigned long long>(target), initially_enabled ? "on" : "off");
  status_ = buf;
  return true;
}

void ErCpuOpt::Remove() {
  if (!installed_.exchange(false, std::memory_order_acq_rel)) return;
  if (target_ != nullptr) {
    MH_DisableHook(target_);
    MH_RemoveHook(target_);
    target_ = nullptr;
  }
  g_orig_run_list_jobs = nullptr;
  status_ = "removed";
}

void ErCpuOpt::SetEnabled(bool enabled) { g_enabled.store(enabled, std::memory_order_release); }
bool ErCpuOpt::Enabled() { return g_enabled.load(std::memory_order_relaxed); }

ErCpuOpt::Stats ErCpuOpt::GetStats() {
  return {g_calls.load(std::memory_order_relaxed), g_jobs.load(std::memory_order_relaxed),
          g_hops_saved.load(std::memory_order_relaxed)};
}

void ErCpuOpt::ResetStats() {
  g_calls.store(0, std::memory_order_relaxed);
  g_jobs.store(0, std::memory_order_relaxed);
  g_hops_saved.store(0, std::memory_order_relaxed);
}

void __fastcall ErCpuOpt::DetourRunListJobs(void* self, const ListCtx* list, void** ctx_arg, long* counter) {
  if (!g_enabled.load(std::memory_order_relaxed) || list == nullptr || list->head == nullptr || ctx_arg == nullptr ||
      counter == nullptr) {
    if (g_orig_run_list_jobs != nullptr) g_orig_run_list_jobs(self, list, ctx_arg, counter);
    return;
  }

  const uint64_t count = list->size;
  if (count == 0) return;

  // Adaptive chunk claiming: 1 item on small lists for even 8-thread balance, 4-8 contiguous items on larger lists
  // to cut cross-core `lock xadd` contention while walking consecutive nodes (1 pointer hop per job).
  const uint32_t chunk = (count >= 128u) ? 8u : (count >= 32u) ? 4u : 1u;

  const ListNode* cur = list->head->next;
  uint64_t cur_idx = 0;
  uint64_t local_jobs = 0;
  uint64_t local_orig_hops = 0;

  for (;;) {
    const int64_t raw = static_cast<int64_t>(InterlockedExchangeAdd(counter, static_cast<LONG>(chunk)));
    if (raw < 0) break;
    const uint64_t start = static_cast<uint64_t>(raw);
    if (start >= count) break;
    const uint64_t end = (std::min)(count, start + chunk);

    uint64_t steps = start - cur_idx;
    while (steps > 0 && cur != nullptr) {
      cur = cur->next;
      --steps;
    }
    if (cur == nullptr) break;
    cur_idx = start;

    for (uint64_t idx = start; idx < end; ++idx) {
      local_orig_hops += idx;
      void* const job = cur->job;
      if (job != nullptr) {
        using ExecuteFn = void(__fastcall*)(void* job, void* arg);
        auto* const vtable = *reinterpret_cast<ExecuteFn* const*>(job);
        vtable[2](job, *ctx_arg);
      }
      ++local_jobs;
      if (idx + 1u < end) {
        cur = cur->next;
        if (cur == nullptr) break;
        ++cur_idx;
      }
    }
  }

  if (local_jobs != 0) {
    const uint64_t saved = (local_orig_hops > cur_idx) ? (local_orig_hops - cur_idx) : 0u;
    g_calls.fetch_add(1, std::memory_order_relaxed);
    g_jobs.fetch_add(local_jobs, std::memory_order_relaxed);
    g_hops_saved.fetch_add(saved, std::memory_order_relaxed);
  }
}

}  // namespace erdlss
