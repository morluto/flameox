#include <pthread.h>
#include <stdlib.h>

static void *allocate(void *size) {
    return malloc(*(size_t *)size);
}

void *allocate_on_thread(size_t size) {
    pthread_t thread;
    if (pthread_create(&thread, NULL, allocate, &size) != 0) {
        return NULL;
    }
    void *address = NULL;
    pthread_join(thread, &address);
    return address;
}
