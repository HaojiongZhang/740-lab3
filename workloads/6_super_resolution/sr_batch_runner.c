#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static void stop_group(int sig) { (void)sig; kill(0,SIGKILL); }
static uint64_t now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;
}
int main(int argc,char **argv) {
    if(argc<3 || argc>10) return 2;
    if(setpgid(0,0) && getpgrp()!=getpid()) return 3;
    signal(SIGTERM,stop_group);signal(SIGINT,stop_group);signal(SIGALRM,stop_group);
    alarm((unsigned)atoi(argv[1]));
    int n=argc-2,codes[8]={0};pid_t pids[8];uint64_t ends[8]={0};
    uint64_t start=now();
    for(int i=0;i<n;i++) {
        pids[i]=fork();
        if(pids[i]<0) stop_group(0);
        if(pids[i]==0) {
            prctl(PR_SET_PDEATHSIG,SIGKILL);
            if(getppid()==1) _exit(125);
            execl("/system/bin/sh","sh","-c",argv[i+2],(char*)NULL);
            _exit(127);
        }
    }
    for(int count=0;count<n;) {
        int status;pid_t pid=waitpid(-1,&status,0);
        if(pid<0) {if(errno==EINTR)continue;stop_group(0);}
        for(int i=0;i<n;i++) if(pids[i]==pid) {
            ends[i]=now();codes[i]=WIFEXITED(status)?WEXITSTATUS(status):128+WTERMSIG(status);count++;break;
        }
    }
    uint64_t end=now();alarm(0);
    printf("{\"start_ns\":%llu,\"end_ns\":%llu,\"batch_wall_ns\":%llu,\"worker_wall_ns\":[",(unsigned long long)start,(unsigned long long)end,(unsigned long long)(end-start));
    for(int i=0;i<n;i++) printf("%s%llu",i?",":"",(unsigned long long)(ends[i]-start));
    printf("],\"exit_codes\":[");
    int failed=0;
    for(int i=0;i<n;i++){printf("%s%d",i?",":"",codes[i]);if(codes[i])failed=1;}
    puts("]}");return failed;
}
