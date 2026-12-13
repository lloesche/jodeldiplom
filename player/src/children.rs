//! The player's single-process contract on Windows: the process asks the
//! system to refuse it any child process ([`restrict_children`]), for its
//! libraries as well as its own code, and can tell whether that holds
//! ([`children_disabled`]). Best-effort hardening, not a security boundary.

use windows::Win32::System::Threading::{
    GetCurrentProcess, GetProcessMitigationPolicy, ProcessChildProcessPolicy,
    SetProcessMitigationPolicy,
};

/// `PROCESS_MITIGATION_CHILD_PROCESS_POLICY.Flags`' `NoChildProcessCreation`.
const NO_CHILD_PROCESS_CREATION: u32 = 1;

/// Asks Windows to refuse this process (this instance of the player only)
/// any child process. `Err` where it does not (an older Windows, or a job
/// or sandbox that sets its own policy).
pub fn restrict_children() -> windows::core::Result<()> {
    let flags = NO_CHILD_PROCESS_CREATION;
    // SAFETY: the policy takes a DWORD with the supplied size and alignment.
    unsafe {
        SetProcessMitigationPolicy(
            ProcessChildProcessPolicy,
            std::ptr::from_ref(&flags).cast(),
            std::mem::size_of_val(&flags),
        )
    }
}

/// Whether Windows refuses this process any child process; `Err` where it
/// cannot say.
pub fn children_disabled() -> windows::core::Result<bool> {
    let mut flags = 0u32;
    // SAFETY: the current process's pseudo handle, and writable policy
    // flags of the size given.
    unsafe {
        GetProcessMitigationPolicy(
            GetCurrentProcess(),
            ProcessChildProcessPolicy,
            std::ptr::from_mut(&mut flags).cast(),
            std::mem::size_of_val(&flags),
        )
    }?;
    Ok(flags & NO_CHILD_PROCESS_CREATION != 0)
}
