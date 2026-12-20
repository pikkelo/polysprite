//! A job object that ends the child processes when the app window's process ends.

use std::ffi::c_void;
use std::mem::{size_of, zeroed};
use std::os::windows::io::AsRawHandle;
use std::process::Child;
use std::ptr::null;
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

pub struct JobGuard(isize);

impl JobGuard {
    pub fn new_kill_on_close() -> Result<Self, String> {
        unsafe {
            let job = CreateJobObjectW(null(), null());
            if job.is_null() {
                return Err(format!(
                    "CreateJobObjectW failed (Win32 error {})",
                    GetLastError()
                ));
            }

            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const c_void,
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                let err = GetLastError();
                CloseHandle(job);
                return Err(format!(
                    "SetInformationJobObject(KILL_ON_JOB_CLOSE) failed (Win32 error {})",
                    err
                ));
            }

            Ok(Self(job as isize))
        }
    }

    pub fn assign(&self, child: &Child) -> Result<(), String> {
        unsafe {
            let proc_handle = child.as_raw_handle() as HANDLE;
            let ok = AssignProcessToJobObject(self.0 as HANDLE, proc_handle);
            if ok == 0 {
                return Err(format!(
                    "AssignProcessToJobObject failed (Win32 error {})",
                    GetLastError()
                ));
            }
            Ok(())
        }
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe {
                CloseHandle(self.0 as HANDLE);
            }
            self.0 = 0;
        }
    }
}
