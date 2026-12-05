#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
OUT="$ROOT/target/vm-module"
mkdir -p "$OUT"
for source in pci_adapter dma_adapter irq_adapter clock_adapter nano_timer_adapter event_work_adapter rom_buffer scheduling_adapter thread_adapter thread_state_adapter rom_fw_adapter gpu_owner memory_copy clock_store_adapter registry_adapter software_manager_adapter; do
 cp "$ROOT/kernel-open/nvidia/$source.c" "$ROOT/kernel-open/nvidia/$source.h" "$OUT/"
done
cp "$ROOT/kernel-open/nvidia/gpu_bridge.h" "$ROOT/kernel-open/nvidia/terminal_owner_retry.h" "$ROOT/kernel-open/nvidia/system_memory_bridge.h" "$ROOT/tests/vm/gpu_close_fault.c" "$OUT/"
# RM API control node: the production adapter, driven from guest userspace.
cp "$ROOT/kernel-open/nvidia/rmapi_node.c" "$ROOT/kernel-open/nvidia/rmapi_node.h" "$ROOT/kernel-open/nvidia/rmapi_plat_io.h" "$ROOT/kernel-open/nvidia/uvm_node.h" "$ROOT/kernel-open/nvidia/dmabuf_p2p.c" "$ROOT/kernel-open/nvidia/dmabuf_p2p.h" "$ROOT/kernel-open/nvidia/ioctl_policy.h" "$OUT/"
gcc -O1 -Wall -Wextra -Werror -static -o "$OUT/rmapi_user_test" "$ROOT/tests/vm/rmapi_user_test.c"
cp "$ROOT/tests/vm/edu_adapter_test.c" "$ROOT/tests/vm/rom_fw_test.c" "$ROOT/tests/vm/rom_fw_test.h" "$OUT/"
cp "$ROOT/tests/vm/rom_cpu_test.c" "$ROOT/tests/vm/fault_word_test.c" "$ROOT/tests/vm/fault_word_test.h" "$OUT/"
cp "$ROOT/tests/dma-mock/page_table_oracle.c" "$ROOT/abi/mmu/volta_dev_mmu.h" "$ROOT/abi/mmu/gp100_dev_ram.h" "$ROOT/abi/mmu/gv100_dev_ram.h" "$OUT/"
cd "$ROOT"
# Same header tree as the production build (utils.mk: SYSOUT / SYSSRC / KERNEL_OUTPUT).
KERNEL_BUILD=${KERNEL_OUTPUT:-${SYSOUT:-${SYSSRC:-/lib/modules/$(uname -r)/build}}}
KERNEL_CONFIG="$KERNEL_BUILD/.config"
RUSTC=${RUSTC:-$(command -v rustc || echo "$HOME/.cargo/bin/rustc")}
RUSTFLAGS="--cfg=nv_rs_build_product_resolved --cfg=nv_rs_edu_guest --edition=2024 --target=x86_64-unknown-none -C opt-level=2 -C panic=abort -C relocation-model=static -C code-model=kernel -C llvm-args=--max-store-memcpy=4096 -C llvm-args=--max-store-memset=4096 -C no-redzone=yes -C force-frame-pointers=yes -C overflow-checks=yes -C embed-bitcode=yes"
# Mirror utils.mk kernel mitigation flags so the EDU guest module links and loads cleanly
# on IBT / call-padding / rethunk / retpoline / SLS kernels (e.g. Arch 7.x, Ubuntu 7.0).
if [ -r "$KERNEL_CONFIG" ]; then
    if grep -q '^CONFIG_X86_KERNEL_IBT=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -Z cf-protection=branch -C jump-tables=no"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -Eq '^CONFIG_MITIGATION_RETHUNK=y$|^CONFIG_RETHUNK=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -Z function-return=thunk-extern"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -Eq '^CONFIG_MITIGATION_RETPOLINE=y$|^CONFIG_RETPOLINE=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -Z retpoline-external-thunk -C jump-tables=no -C unsafe-allow-abi-mismatch=retpoline,retpoline-external-thunk"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -Eq '^CONFIG_MITIGATION_SLS=y$|^CONFIG_SLS=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -C target-feature=+harden-sls-ret,+harden-sls-ijmp"
    fi
    if grep -q '^CONFIG_CALL_PADDING=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        PAD_BYTES=$(sed -n 's/^CONFIG_FUNCTION_PADDING_BYTES=\([0-9][0-9]*\)$/\1/p' "$KERNEL_CONFIG" 2>/dev/null | head -n 1)
        PAD_BYTES=${PAD_BYTES:-16}
        RUSTFLAGS="$RUSTFLAGS -Z patchable-function-entry=${PAD_BYTES},${PAD_BYTES}"
        export RUSTC_BOOTSTRAP=1
    fi
    if grep -q '^CONFIG_FUNCTION_ALIGNMENT_16B=y$' "$KERNEL_CONFIG" 2>/dev/null; then
        RUSTFLAGS="$RUSTFLAGS -C llvm-args=-align-all-functions=4"
    fi
fi
"$RUSTC" $RUSTFLAGS --crate-name nv_rs_abi --crate-type=rlib src/common/abi/src/lib.rs -o "$OUT/libnv_rs_abi.rlib"
"$RUSTC" $RUSTFLAGS --crate-name nv_rs_core --crate-type=rlib src/nvidia/src/lib.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" -o "$OUT/libnv_rs_core.rlib"
"$RUSTC" $RUSTFLAGS --crate-name vm_rust_backing --crate-type=staticlib -C lto=fat tests/vm/rust_backing.rs --extern nv_rs_abi="$OUT/libnv_rs_abi.rlib" --extern nv_rs_core="$OUT/libnv_rs_core.rlib" -L dependency="$OUT" -o "$OUT/libvm_rust_backing.a"
python3 "$ROOT/tools/prepare_kernel_archive.py" "$OUT/libvm_rust_backing.a" "$OUT/libvm_rust_backing.kernel.a"
ld -r --gc-sections --whole-archive "$OUT/libvm_rust_backing.kernel.a" --no-whole-archive -u vm_rust_backing -u vm_rust_backing_size -u vm_rust_backing_align -u vm_gpu_lease_size -u vm_gpu_lease_acquire -u vm_gpu_lease_ready -u vm_gpu_lease_drop -u vm_gpu_registers_size -u vm_gpu_registers_acquire -u vm_gpu_registers_read -u vm_gpu_registers_write -u vm_gpu_registers_drop -u vm_gpu_locked_size -u vm_gpu_locked_acquire -u vm_cold_msi_config -u vm_gpu_locked_read -u vm_gpu_locked_write -u vm_gpu_locked_drop -u vm_gpu_waited_acquire -u vm_native_memory -u vm_gpu_registry_probe -u vm_gpu_registry_removed -u vm_nano_timer -u vm_os_event -u vm_device_software -u vm_first_open_cpu_state -u vm_software_manager_init -u vm_software_manager_shutdown -u vm_nano_size -u vm_nano_hold -u vm_nano_removed -u vm_host_services -u vm_host_irq_services -u vm_thread_state -u nv_rs_gpu_state_size -u nv_rs_gpu_state_align -u nv_rs_gpu_prepare_owned -u nv_rs_gpu_set_probe_identity -u nv_rs_gpu_first_open -u nv_rs_gpu_registry_publish -u nv_rs_gpu_registry_retire -u nv_rs_gpu_mark_removed -u nv_rs_gpu_release_driver -u nv_rs_gpu_retry_cleanup -u nv_rs_gpu_retry_gp100_hbm_restore -u nv_rs_gpu_close -u nv_rs_sysmem_state_size -u nv_rs_sysmem_state_align -u nv_rs_sysmem_prepare -u nv_rs_sysmem_allocate -u nv_rs_sysmem_close -u nv_rs_rmapi_state_size -u nv_rs_rmapi_state_align -u nv_rs_rmapi_init -u nv_rs_rmapi_gpu_add -u nv_rs_rmapi_gpu_remove -u nv_rs_rmapi_gpu_minor -u nv_rs_rmapi_gpu_uuid -u nv_rs_rmapi_gpu_open -u nv_rs_rmapi_attach_register_count -u nv_rs_rmapi_attach_register -u nv_rs_rmapi_gpu_needs_registers -u nv_rs_rmapi_gpu_attach_registers -u nv_rs_rmapi_set_host_bridge -u nv_rs_rmapi_set_cpu_info -u nv_rs_rmapi_set_force_p2p -u nv_rs_rmapi_set_gsp_abi -u nv_rs_rmapi_set_driver_version -u nv_rs_rmapi_set_strict_version_check -u nv_rs_rmapi_get_driver_version -u nv_rs_rmapi_gpu_release -u nv_rs_rmapi_register_fd -u nv_rs_rmapi_resolve_dmabuf_object -u nv_rs_rmapi_dmabuf_unpin -u nv_rs_rmapi_prepare -u nv_rs_rmapi_prepare_alloc -u nv_rs_rmapi_nested_plan -u nv_rs_rmapi_execute -u nv_rs_rmapi_copy_fault -u nv_rs_rmapi_close -u nv_rs_rmapi_rc_recover_fault -u nv_rs_gpu_nice_set_policy -u nv_rs_gpu_nice_get_policy -u nv_rs_gpu_nice_refresh_fallbacks -u nv_rs_gpu_nice_get_row -u nv_rs_gpu_nice_active_count -u nv_rs_gpu_nice_has_tracked -u nv_rs_gpu_nice_list_pids -u nv_rs_gpu_nice_query_pid -u nv_rs_gpu_nice_preview_nice -u nv_rs_gpu_nice_set_pid -u nv_rs_gpu_nice_sync_pid -u nv_rs_gpu_nice_drain -u nv_rs_gpu_nice_desktop_comm -u nv_rs_gpu_nice_copy_custom_comms -u nv_rs_alloc_reg_can_admit -u nv_rs_alloc_reg_insert -u nv_rs_alloc_reg_find -u nv_rs_alloc_reg_retain -u nv_rs_alloc_reg_retain_ptr -u nv_rs_alloc_reg_mark_freed_and_put -u nv_rs_alloc_reg_put_ptr -u nv_rs_alloc_reg_for_each -u nv_rs_alloc_reg_total_pages -u nv_rs_alloc_reg_pop_any -u nv_rs_alloc_reg_release_storage -u nv_rs_dma_reg_find -u nv_rs_dma_reg_insert -u nv_rs_dma_reg_pop_for_alloc -u nv_rs_dma_reg_pop_for_dev -u nv_rs_file_map_insert_alloc -u nv_rs_file_map_insert_io -u nv_rs_file_map_insert_io_scatter -u nv_rs_file_map_get -u nv_rs_file_map_take -u nv_rs_file_map_remove -u nv_rs_gpu_slot_activate -u nv_rs_gpu_slot_deactivate -u nv_rs_gpu_slot_is_live_gen -u nv_rs_gpu_slot_set_numa -u nv_rs_gpu_slot_validate_bar0 -u nv_rs_gpu_slot_validate_bar1 -u nv_rs_modeset_register_gpu -u nv_rs_modeset_unregister_gpu -u nv_rs_sysmem_pool_push -u nv_rs_sysmem_pool_pop_batch -u nv_rs_sysmem_pool_pop_for_trim -u nv_rs_sysmem_pool_len -u nv_rs_sysmem_pool_release_storage -u nv_rs_sysmem_make_uncached -u nv_rs_sysmem_may_release -u nv_rs_pinned_area_bytes -u nv_rs_pinned_range_cache -u nv_rs_pinned_sources_add -u nv_rs_uvm_dma_bits_for_boot0 -u nv_rs_gp107_runtime_quarantined -o "$OUT/rust_backing.o_binary"
# --strip-debug: with -C lto=fat the object carries core's DWARF, which pahole cannot encode
# when the kernel builds module BTF (same failure #42 fixed for the production module).
objcopy --strip-debug --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame --remove-section=.eh_frame_hdr --remove-section=.gcc_except_table "$OUT/rust_backing.o_binary"
cat > "$OUT/Makefile" <<'MAKEFILE'
include $(src)/../../kernel-open/compat_probes.mk
obj-m += nv_rs_edu_test.o
nv_rs_edu_test-y := edu_adapter_test.o pci_adapter.o dma_adapter.o irq_adapter.o clock_adapter.o nano_timer_adapter.o event_work_adapter.o rom_buffer.o rom_cpu_test.o scheduling_adapter.o thread_adapter.o thread_state_adapter.o rom_fw_adapter.o rom_fw_test.o fault_word_test.o gpu_owner.o gpu_close_fault.o memory_copy.o clock_store_adapter.o registry_adapter.o software_manager_adapter.o dmabuf_p2p.o rmapi_node.o rust_backing.o page_table_oracle.o
ccflags-y += -DNV_RS_PCI_TEST_EDU -DNV_RS_ROM_FW_VM_FIXTURE -Dnv_rs_dma_context_close=nv_rs_dma_context_close_inner
quiet_cmd_rustcopy = RUSTOBJ $@
      cmd_rustcopy = cp $< $@
targets += rust_backing.o
$(obj)/rust_backing.o: $(src)/rust_backing.o_binary FORCE
	$(call if_changed,rustcopy)
MAKEFILE
# clang-built kernels need LLVM=1 for external modules (see utils.mk).
if [ -z "${LLVM+x}" ] && grep -q '^CONFIG_CC_IS_CLANG=y$' "$KERNEL_BUILD/.config" 2>/dev/null; then export LLVM=1; fi
make -C "$KERNEL_BUILD" M="$OUT" modules
python3 "$ROOT/tools/vm/verify_rust_guest.py"
