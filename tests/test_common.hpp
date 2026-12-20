// Shared test helpers for standalone regression binaries.
// SPDX-License-Identifier: MIT
#pragma once

namespace erdlss_test {

void Check(bool ok, const char* description);
int CheckCount();

// Runs all DXR 1.1 RT GPU regression checks (BLAS batcher, timer, debug display).
void CheckRtGpuSuite();

}  // namespace erdlss_test
