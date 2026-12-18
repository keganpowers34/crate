/* Harness-only stub: crate-run links libslirp unconditionally; the bench never uses --net. */
#include <stdlib.h>

void *slirp_new(void){abort();} void slirp_cleanup(void){abort();} void slirp_pollfds_fill_socket(void){abort();}
void slirp_pollfds_poll(void){abort();} void slirp_input(void){abort();} int slirp_add_hostfwd(void){abort();}
const char *slirp_version_string(void){return "stub";}
