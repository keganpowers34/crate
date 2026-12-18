// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Build: gcc -O2 -shared -fPIC -I<qemu>/include/qemu -I<glib-2.0 include dirs> sitepage.c -o libsitepage.so
// Run:   qemu-aarch64 -L <rootfs> -plugin ./libsitepage.so -d plugin -D log <guest program>
// Used for docs/MEMCHECKS.md.
/* qemu plugin: how often a load/store touches the same 4 KiB page as
 * (a) the last execution of the same instruction (per-site cache),
 * (b) the last access through the same base register and kind (per-register cache).
 * Usage: -plugin ./libsitepage.so -d plugin -D log */
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct {
    uint64_t last_page;
    uint64_t n, hit, reghit;
    uint32_t rn;
    uint64_t pc;
} Site;

static GHashTable *sites;
static uint64_t regpage[2][32];
static uint64_t tot[2], site_hit[2], reg_hit[2], both_miss[2];

static void on_mem(unsigned int vcpu, qemu_plugin_meminfo_t info, uint64_t va, void *ud)
{
    Site *s = ud;
    int st = qemu_plugin_mem_is_store(info) ? 1 : 0;
    uint64_t pg = va >> 12;
    s->n++;
    tot[st]++;
    int a = s->last_page == pg, b = regpage[st][s->rn] == pg;
    if (a) { s->hit++; site_hit[st]++; }
    if (b) { s->reghit++; reg_hit[st]++; }
    if (!a && !b) both_miss[st]++;
    s->last_page = pg;
    regpage[st][s->rn] = pg;
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        uint32_t w = 0;
        qemu_plugin_insn_data(insn, &w, 4);
        /* loads and stores: op0 x1x0 */
        if (((w >> 25) & 5) != 4) continue;
        uint64_t pc = qemu_plugin_insn_vaddr(insn);
        Site *s = g_hash_table_lookup(sites, GUINT_TO_POINTER(pc));
        if (!s) {
            s = g_new0(Site, 1);
            s->last_page = ~0ull;
            s->rn = (w >> 5) & 31;
            s->pc = pc;
            g_hash_table_insert(sites, GUINT_TO_POINTER(pc), s);
        }
        qemu_plugin_register_vcpu_mem_cb(insn, on_mem, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW, s);
    }
}

static gint cmp(gconstpointer a, gconstpointer b)
{
    const Site *x = *(Site *const *)a, *y = *(Site *const *)b;
    return x->n < y->n ? 1 : x->n > y->n ? -1 : 0;
}

static void at_exit(qemu_plugin_id_t id, void *p)
{
    GString *o = g_string_new("");
    for (int st = 0; st < 2; st++)
        g_string_append_printf(o, "%s: n %" PRIu64 " site_hit %" PRIu64 " reg_hit %" PRIu64 " both_miss %" PRIu64 "\n",
                               st ? "store" : "load", tot[st], site_hit[st], reg_hit[st], both_miss[st]);
    GPtrArray *a = g_hash_table_get_values_as_ptr_array(sites);
    g_ptr_array_sort(a, cmp);
    for (guint i = 0; i < a->len && i < 60; i++) {
        Site *s = a->pdata[i];
        g_string_append_printf(o, "site %" PRIx64 " rn %u n %" PRIu64 " hit %.3f reghit %.3f\n", s->pc, s->rn, s->n,
                               (double)s->hit / s->n, (double)s->reghit / s->n);
    }
    qemu_plugin_outs(o->str);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    sites = g_hash_table_new(NULL, NULL);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
