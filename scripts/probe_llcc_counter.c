#define _GNU_SOURCE
#include <errno.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

/* Only probe the documented LLCC read event, not arbitrary register/event IDs.
 * A nonzero result proves counting, not event units or GPU/NPU coverage. */
int main(int argc,char **argv) {
    if(argc != 2) return 2;
    cpu_set_t cpus;
    CPU_ZERO(&cpus); CPU_SET(0,&cpus);
    if(sched_setaffinity(0,sizeof(cpus),&cpus)) return 3;
    struct perf_event_attr attr = {0};
    attr.size = sizeof(attr);
    attr.type = (unsigned)strtoul(argv[1],NULL,0);
    attr.config = 0x1000;
    attr.disabled = 1;
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    int fd = syscall(__NR_perf_event_open,&attr,-1,0,-1,PERF_FLAG_FD_CLOEXEC);
    if(fd < 0) { printf("{\"opened\":false,\"errno\":%d}\n",errno); return 1; }
    const size_t size = 64*1024*1024;
    volatile unsigned char *data = malloc(size);
    if(!data) {close(fd);return 4;}
    for(size_t i=0;i<size;i+=64) data[i]=(unsigned char)i;
    uint64_t idle[3]={0},work[3]={0},sum=0;
    ioctl(fd,PERF_EVENT_IOC_RESET,0);
    if(ioctl(fd,PERF_EVENT_IOC_ENABLE,0)) {printf("{\"enable_errno\":%d}\n",errno);close(fd);free((void*)data);return 1;}
    usleep(10000);
    ssize_t n0=read(fd,idle,sizeof(idle));
    for(int rep=0;rep<2;rep++)
        for(size_t i=0;i<size;i+=64) sum+=data[i];
    ssize_t n1=read(fd,work,sizeof(work));
    ioctl(fd,PERF_EVENT_IOC_DISABLE,0);
    close(fd);free((void*)data);
    printf("{\"opened\":true,\"read_bytes\":[%zd,%zd],\"idle_count\":%llu,\"after_stream_count\":%llu,\"enabled_ns\":%llu,\"running_ns\":%llu,\"checksum\":%llu,\"scope\":\"CPU0 system-wide LLCC read event; units and accelerator coverage unverified\"}\n",
           n0,n1,(unsigned long long)idle[0],(unsigned long long)work[0],
           (unsigned long long)work[1],(unsigned long long)work[2],(unsigned long long)sum);
    return 0;
}
