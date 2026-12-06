#define NV_RS_PCI_HOST_FIXTURE
#include "../../../kernel-open/nvidia/pci_adapter.c"
#include <stdio.h>
static struct pci_driver own={"nvidia_rs"},other={"nvidia"};
static unsigned int checks;
#define CHECK(v) do{assert(v);checks++;}while(0)
static struct pci_dev initial(void){struct pci_dev p={0};p.driver=&own;p.vendor=0x10de;p.device=0x1b87;p.class=0x030200;p.references=1;p.start=0x100000;p.length=sizeof mmio;p.flags=IORESOURCE_MEM;return p;}
static void clean(struct pci_dev*p){CHECK(p->references==1&&p->enables==0&&p->region==0&&p->mappings==0&&allocations==0);}
int main(void){
 struct pci_dev p=initial();struct nv_rs_pci *lease=(void*)1;current=&p;(void)current;
 p.driver=&other;CHECK(nv_rs_pci_open(&p,&lease)==-EPERM&&lease==NULL);clean(&p);
 p=initial();p.class=0x030100;CHECK(nv_rs_pci_open(&p,&lease)==-ENODEV);clean(&p);
 p=initial();p.length=0xa00;CHECK(nv_rs_pci_open(&p,&lease)==-ENXIO);clean(&p);
 for(fail_at=1;fail_at<=5;fail_at++){p=initial();lease=(void*)1;CHECK(nv_rs_pci_open(&p,&lease)!=0&&lease==NULL);clean(&p);}fail_at=0;
 p=initial();CHECK(!nv_rs_pci_open(&p,&lease));CHECK(p.references==2&&p.region&&p.enables==1&&p.mappings==1);CHECK(p.dev.mask==UINT32_MAX);
 struct pci_dev second=initial();
 struct nv_rs_pci *second_lease=NULL;
 CHECK(!nv_rs_pci_open(&second,&second_lease));
 unsigned long first_flags=nv_rs_pci_timer_irq_lock(lease);
 CHECK(lease->timer_irq.held&&!second_lease->timer_irq.held);
 unsigned long fifo_flags=nv_rs_pci_fifo_irq_lock(lease);
 CHECK(lease->fifo_irq.held&&!second_lease->fifo_irq.held);
 nv_rs_pci_fifo_irq_unlock(lease,fifo_flags);
 CHECK(!lease->fifo_irq.held&&lease->timer_irq.held);
 unsigned long second_flags=nv_rs_pci_timer_irq_lock(second_lease);
 nv_rs_pci_timer_irq_unlock(lease,first_flags);
 CHECK(!lease->timer_irq.held&&second_lease->timer_irq.held);
 nv_rs_pci_timer_irq_unlock(second_lease,second_flags);
 CHECK(!second_lease->timer_irq.held);
 nv_rs_pci_put(second_lease);
 CHECK(second.references==1&&!second.enables&&!second.region&&!second.mappings&&allocations==1);
 u64 mapped=1,physical=2,extent=3;
 CHECK(!nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent));
 CHECK(mapped==(u64)(unsigned long)mmio&&physical==p.start&&extent==p.length);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(nv_rs_pci_device_id(lease)==0x1b87);CHECK(nv_rs_pci_device_id(NULL)==0);
 CHECK(nv_rs_pci_bar0_info(lease,NULL,&physical,&extent)==-EINVAL);
 CHECK(nv_rs_pci_bar0_info(NULL,&mapped,&physical,&extent)==-EINVAL);
 p.disconnected=true;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);p.disconnected=false;
 /* Lookup never acquires resources or changes another driver's device. */
 struct pci_dev target=initial();target.driver=&other;target.domain=0x12345;target.bus=255;target.slot=31;target.function=7;lookup_device=&target;
 bool present=true;unsigned int queries=lookup_calls;
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);
 CHECK(target.references==1&&lookup_gets==1&&lookup_puts==1&&target.enables==0&&target.region==0&&target.mappings==0&&target.driver==&other);
 CHECK(mmio_reads==0&&mmio_writes==0);
 CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,6,&present)&&!present);CHECK(lookup_calls==queries+2&&lookup_gets==1&&lookup_puts==1);
 target.disconnected=true;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&!present);CHECK(target.references==1&&lookup_gets==lookup_puts);target.disconnected=false;
 queries=lookup_calls;
 const u32 bad[][4]={{0x80000000u,0,0,0},{UINT32_MAX,0,0,0},{0,256,0,0},{0,0,32,0},{0,0,0,8}};
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++){present=true;CHECK(nv_rs_pci_function_present(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],&present)==-EINVAL&&!present);}
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_function_present(lease,0,0,0,0,NULL)==-EINVAL);CHECK(nv_rs_pci_function_present(NULL,0,0,0,0,&present)==-EINVAL&&!present);
 target.domain=INT_MAX;CHECK(!nv_rs_pci_function_present(lease,target.domain,target.bus,target.slot,target.function,&present)&&present);CHECK(target.references==1&&lookup_gets==lookup_puts);
 /* Config reads are separate from presence and preserve absent/error values. */
 u32 cfg=0;config_space[0xffc/4]=UINT32_MAX;
 CHECK(!nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0xffc,&cfg)&&cfg==UINT32_MAX);
 CHECK(target.references==1&&lookup_gets==lookup_puts&&config_reads==1);
 cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,6,0,&cfg)==-ENOENT&&cfg==0);
 target.disconnected=true;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-ENODEV&&cfg==0);target.disconnected=false;
 config_read_error=0x86;cfg=123;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0,&cfg)==-EIO&&cfg==0);config_read_error=0;
 CHECK(target.references==1&&lookup_gets==lookup_puts);
 queries=lookup_calls;CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,1,&cfg)==-EINVAL);CHECK(nv_rs_pci_read_config32(lease,target.domain,target.bus,target.slot,target.function,0x1000,&cfg)==-ERANGE);
 for(unsigned int i=0;i<sizeof bad/sizeof bad[0];i++)CHECK(nv_rs_pci_read_config32(lease,bad[i][0],bad[i][1],bad[i][2],bad[i][3],0,&cfg)==-EINVAL);
 CHECK(lookup_calls==queries);CHECK(nv_rs_pci_read_config32(lease,0,0,0,0,0,NULL)==-EINVAL);
 CHECK(!mmio_reads&&!mmio_writes&&target.enables==0&&target.region==0&&target.mappings==0);
 /* Looking up our own owned device balances its extra temporary reference too. */
 lookup_device=&p;CHECK(!nv_rs_pci_function_present(lease,0,0,0,0,&present)&&present);CHECK(p.references==2);
 lookup_device=NULL;
 u32 v=0xabcdef;CHECK(nv_rs_pci_read32(lease,1,&v)==-EINVAL&&v==0xabcdef);CHECK(nv_rs_pci_read32(lease,sizeof mmio,&v)==-ERANGE);
 CHECK(!nv_rs_pci_write32(lease,4,0x12345678));CHECK(!nv_rs_pci_read32(lease,4,&v)&&v==0x12345678);CHECK(!nv_rs_pci_flush32(lease,4,&v));
 CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(!nv_rs_pci_dma_acquire(lease,48));CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);CHECK(nv_rs_pci_dma_acquire(lease,32)==-EBUSY);CHECK(p.dev.mask==((1ULL<<48)-1));
 nv_rs_pci_dma_release(lease);CHECK(nv_rs_pci_negotiate_dma(lease,32)==-EBUSY);nv_rs_pci_dma_release(lease);CHECK(!nv_rs_pci_negotiate_dma(lease,32));
 CHECK(nv_rs_pci_negotiate_dma(lease,0)==-EINVAL);CHECK(nv_rs_pci_negotiate_dma(lease,65)==-EINVAL);
 /* Widening raises only the streaming mask: 32-bit leases, old and new, and the coherent mask stay. */
 CHECK(!nv_rs_pci_dma_acquire(lease,32));CHECK(!nv_rs_pci_widen_dma(lease,47));CHECK(p.dev.stream==((1ULL<<47)-1)&&p.dev.mask==UINT32_MAX);
 CHECK(!nv_rs_pci_dma_acquire(lease,32));CHECK(!nv_rs_pci_widen_dma(lease,40));CHECK(p.dev.stream==((1ULL<<47)-1));CHECK(nv_rs_pci_widen_dma(lease,65)==-EINVAL);
 /* One log line when the mask is raised; a refused raise keeps the mask and warns once per device. */
 CHECK(dev_infos==1&&dev_warns==0);fail_at=6;CHECK(nv_rs_pci_widen_dma(lease,64)==-EIO);CHECK(nv_rs_pci_widen_dma(lease,64)==-EIO);fail_at=0;
 CHECK(dev_warns==1&&dev_infos==1&&p.dev.stream==((1ULL<<47)-1));
 nv_rs_pci_dma_release(lease);nv_rs_pci_dma_release(lease);
 p.pcie = true;
 CHECK(!nv_rs_pci_bus_master(lease, true) && p.master);
 CHECK(!nv_rs_pci_quiesce_dma(lease) && !p.master);
 p.command_read_error = -EIO;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.command_read_error = 0;
 p.pending_timeout = true;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -ETIMEDOUT);
 p.pending_timeout = false;
 p.device_status = PCI_EXP_DEVSTA_TRPND;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status = U16_MAX;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status = 0;
 p.device_status_read_error = -EIO;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -EIO);
 p.device_status_read_error = 0;
 p.pcie = false;
 CHECK(nv_rs_pci_quiesce_dma(lease) == -ENODEV);
 CHECK(!nv_rs_pci_bus_master(lease,true)&&p.master);CHECK(nv_rs_pci_get(lease));nv_rs_pci_mark_removed(lease);CHECK(nv_rs_pci_is_removed(lease));CHECK(nv_rs_pci_read32(lease,0,&v)==-ENODEV);CHECK(nv_rs_pci_write32(lease,0,0)==-ENODEV);CHECK(nv_rs_pci_dma_acquire(lease,32)==-ENODEV);CHECK(nv_rs_pci_bus_master(lease,true)==-ENODEV);
 queries=lookup_calls;present=true;CHECK(nv_rs_pci_function_present(lease,0,0,0,0,&present)==-ENODEV&&!present&&lookup_calls==queries);
 mapped=11;physical=22;extent=33;CHECK(nv_rs_pci_bar0_info(lease,&mapped,&physical,&extent)==-ENODEV);
 CHECK(mapped==11&&physical==22&&extent==33);
 nv_rs_pci_put(lease);CHECK(p.references==2&&p.region==1);nv_rs_pci_put(lease);clean(&p);CHECK(!p.master);CHECK(warnings==0);
 /* Exercise the real remove and deferred-drain paths. */
 p=initial();p.pcie=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);
 nv_rs_pci_retain_devinit_dma(lease);
 CHECK(fixture_pci_module_refs==1);
 p.pending_timeout=true;
 nv_rs_pci_mark_removed(lease);
 p.driver=NULL;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-ETIMEDOUT);
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-ETIMEDOUT);
 p.pending_timeout=false;p.master=true;p.dev.locked=true;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EBUSY&&p.master);
 p.dev.locked=false;p.driver=&other;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EBUSY&&p.master);
 p.driver=NULL;
 CHECK(!nv_rs_pci_drain_removed_dma(lease)&&!p.master);
 /* A new driver can enable DMA before the drained owner's last put. */
 p.driver=&other;
 CHECK(!pci_enable_device_mem(&p));
 pci_set_master(&p);
 nv_rs_pci_put(lease);
 CHECK(p.master&&p.enables==1);
 pci_disable_device(&p);clean(&p);
 CHECK(fixture_pci_module_refs==0);

 /* A rebinding probe owns the device lock. It can drain the old binding
  * before BAR setup, even though the unbound worker cannot take that lock. */
 p=initial();p.pcie=true;p.pending_timeout=true;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);
 nv_rs_pci_mark_removed(lease);
 p.dev.locked=true;
 CHECK(nv_rs_pci_open(&p,&second_lease)==-ETIMEDOUT&&!second_lease);
 CHECK(fixture_pci_module_refs==1&&p.region==1&&p.mappings==1);
 p.pending_timeout=false;
 CHECK(nv_rs_pci_open(&p,&second_lease)==-EAGAIN&&!second_lease);
 CHECK(!nv_rs_pci_drain_removed_dma(lease));
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 CHECK(!nv_rs_pci_open(&p,&second_lease));
 nv_rs_pci_mark_removed(second_lease);nv_rs_pci_put(second_lease);clean(&p);

 /* A permanent config error must keep the pin and mappings until disconnect. */
 p=initial();p.pcie=true;p.command_read_error=-EIO;
 CHECK(!nv_rs_pci_open(&p,&lease));
 nv_rs_pci_retain_devinit_dma(lease);nv_rs_pci_mark_removed(lease);p.driver=NULL;
 CHECK(nv_rs_pci_drain_removed_dma(lease)==-EIO&&fixture_pci_module_refs==1);
 p.disconnected=true;
 CHECK(!nv_rs_pci_drain_removed_dma(lease));
 nv_rs_pci_put(lease);clean(&p);CHECK(fixture_pci_module_refs==0);
 printf("{\"production_pci_mock_checks\":%u,\"physical_device_access\":false}\n",checks);return 0;
}
