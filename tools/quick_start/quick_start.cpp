// One-shot native resume for Elden Ring 1.17.2 (eldenring.exe 2.7.2.0).
#include <windows.h>
#include <cstring>

namespace {
BYTE *game;
using TitleUpdate = void (*)(BYTE *, float, const void *);
TitleUpdate updateTitle;
using SetVisible = void (*)(BYTE *, bool);
SetVisible setVisible;

void UpdateTitle(BYTE *dialog, float dt, const void *input)
{
    // These two clips belong to TitleTopDialog. The loader and modal messages
    // are separate clips and retain their normal visibility.
    const bool resuming = *reinterpret_cast<const volatile BYTE *>(game + 0x4590c7c) != 0;
    updateTitle(dialog, dt, input);
    if (resuming) {
        setVisible(dialog + 0xa48, false);          // 05_000_Title / Top
        setVisible(dialog + 0xaa8 + 0x70, false);  // 05_001_Title_Logo
    }
}

static bool RequestResume()
{
    game = reinterpret_cast<BYTE *>(GetModuleHandleW(L"eldenring.exe"));
    if (!game) return false;
    const auto dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(game);
    const auto nt = reinterpret_cast<const IMAGE_NT_HEADERS64 *>(game + dos->e_lfanew);
    if (nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
        nt->FileHeader.TimeDateStamp != 0x6aabf7e7 || nt->OptionalHeader.SizeOfImage != 0x5dfd600)
        return false;

    // The title update consults this byte at RVA 0x9ac443. After save discovery
    // the load job consumes it at 0x9aae94 and checks the selected slot.
    // Both accessor instructions below address the same writable byte.
    const BYTE getter[] = {0x0f, 0xb6, 0x05, 0xc5, 0x77, 0x70, 0x03, 0xc3};
    const BYTE setter[] = {0x88, 0x0d, 0xa6, 0x77, 0x70, 0x03, 0xc3};
    if (std::memcmp(game + 0xe894b0, getter, sizeof getter) ||
        std::memcmp(game + 0xe894d0, setter, sizeof setter))
        return false;

    updateTitle = reinterpret_cast<TitleUpdate>(game + 0x9ac260);
    setVisible = reinterpret_cast<SetVisible>(game + 0x734640);
    auto slot = reinterpret_cast<TitleUpdate *>(game + 0x2b2b5e8);
    if (*slot != updateTitle) return false;
    DWORD originalProtection;
    if (!VirtualProtect(slot, sizeof(*slot), PAGE_READWRITE, &originalProtection)) return false;
    *slot = UpdateTitle;
    DWORD unused;
    VirtualProtect(slot, sizeof(*slot), originalProtection, &unused);
    reinterpret_cast<void (*)(bool)>(game + 0xe894d0)(true);
    return true;
}
} // namespace

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID)
{
    return reason != DLL_PROCESS_ATTACH || RequestResume();
}
