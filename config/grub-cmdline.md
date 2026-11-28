# Setting `amdgpu.noretry=1` on the kernel command line

## Why the kernel cmdline, and not modprobe

`amdgpu` is **loaded from the initramfs**, before `/etc/modprobe.d` on the root
filesystem is consulted for parameters in the usual way. In practice:

- A plain `options amdgpu noretry=1` in `/etc/modprobe.d/` only takes effect for
  modules loaded *after* the initramfs stage. `amdgpu` is already loaded by
  then, so the option is ignored until you also rebuild the initramfs.
- The kernel command line is parsed by the kernel itself at boot, before any
  module loads, so the parameter is applied no matter when or from where
  `amdgpu` is loaded.

Because of this, the command line is the **preferred and more reliable** method.
The modprobe variant is kept in [`amdgpu-noretry.conf`](amdgpu-noretry.conf) as a
fallback, with its extra `update-initramfs` requirement called out explicitly.

Both methods require a **reboot**. There is no runtime switch.

## Exact commands (Ubuntu / Debian, GRUB)

```bash
sudo cp -a /etc/default/grub /etc/default/grub.bak
sudo sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 amdgpu.noretry=1"/' /etc/default/grub
grep GRUB_CMDLINE_LINUX_DEFAULT /etc/default/grub
sudo update-grub
# reboot required
```

The `cp -a` backup is mandatory (see `AGENTS.md`: always back up `/etc` files to
`<file>.bak` before editing). If the `sed` is ever run twice, remove the
duplicate parameter from the resulting line; duplicate kernel parameters are
undefined in effect and at best redundant.

Then reboot and verify.

## Verification

```bash
cat /sys/module/amdgpu/parameters/noretry
# must print: 1
```

Also confirm the boot actually received it:

```bash
grep -o 'amdgpu.noretry=[^ ]*' /proc/cmdline
cat /sys/module/amdgpu/parameters/noretry
```

## Why it cannot be fixed at runtime

```bash
$ ls -l /sys/module/amdgpu/parameters/noretry
-rw-r--r-- 1 root root 4096 ... /sys/module/amdgpu/parameters/noretry
```

The parameter is **`0644 root`**: root-owned and **read-only even for root**
unless the module declares it writable (it does not). Writing to it fails with
`EACCES`/`EPERM`. Do not waste time with `echo 1 | sudo tee`; it will not take
effect. A reboot with the parameter set at load time is the only way.

## Expected side effect

The boot still performs **one `MODE2` reset during `amdgpu` init**, before
`noretry` can prevent it. This is normal on this APU and is not the bug this
setting fixes. After boot, with `noretry=1`, HIP workloads should not trigger
further resets.

## Reverting

```bash
sudo cp -a /etc/default/grub.bak /etc/default/grub
sudo update-grub
# reboot
```
