// EventGeM head command scheduler for a hypothetical LPDDR5-PIM controller.
// Ramulator 2.1 checks ordinary LPDDR5 commands; bank operations and controller compute are project extensions.
#include "ramulator/base/config.h"
#include "ramulator/dram/device.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Ramulator;
using std::array;
using std::vector;
using Queues = array<vector<int>, 16>; // burst offsets in each bank
using Counters = std::map<std::string, long long>;
constexpr int CHANNELS = 8, BANKS = 16, BURST = 32, ROW_BURSTS = 64, REGS = 8;
static int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}


std::array<Clk_t, 2048> ready;
std::array<Clk_t, 2049> eligible, issued, visible;
struct Engine {
    bool publication = false;
    Queues publish_ids;

    DRAMDevice dev;
    const int ch;
    bool gathering = false;
    int rd, wr, act1, act2, ref, casr, casw;
    int refi, rfc, read_latency, wlat, rtp, wck_read, wck_write, write_restore, write_to_read;
    Clk_t clk = 0, next_refresh, done = 0, sync_until = -1, last_local = -100, last_store = -100;
    Clk_t next_local = 0;
    double next_dq = 0, dq_gap;
    int rotation = 0, width, interval;
    Counters stats;
    Engine(const ConfigNode &cfg, int cid, int fanout, int period, double gap)
        : ch(cid), dq_gap(gap), width(fanout), interval(period) {
        dev.init(DRAMSpec::create("LPDDR5", cfg));
        dev.set_channel_id(ch);
        auto id = [&](const char *s) {
            return dev.m_spec->get_command_id(s);
        };
        rd = id("RD");
        wr = id("WR");
        act1 = id("ACT1");
        act2 = id("ACT2");
        casr = id("CAS_RD");
        casw = id("CAS_WR");
        ref = id("REFab");
        auto t = [&](const char *s) {
            return dev.m_spec->get_timing_value(s);
        };
        next_refresh = refi = t("nREFI");
        rfc = t("nRFC");
        read_latency = dev.m_spec->read_latency;
        wlat = t("nCWL") + t("nBL_min") + 1;
        rtp = t("nRTP");
        wck_read = t("nCL") + t("nBL_max") + t("nWCKPST");
        wck_write = t("nCWL") + t("nBL_max") + t("nWCKPST");
        write_restore = wlat + t("nWR");
        write_to_read = t("nCWL") + t("nBL_max") + t("nWTRL");
        if (dev.m_spec->get_timing_value("tCK_ps") != 1250)
            throw std::runtime_error("wrong CK period");
    }
    AddrVec_t addr(int b, int burst)const {
        return {ch, 0, b % 4, b / 4, burst / ROW_BURSTS, (burst % ROW_BURSTS) * 16};
    }
    void issue(int cmd, const AddrVec_t &a) {
        if (!dev.check_timing(cmd, a, clk))
            throw std::runtime_error("illegal command timing");
        dev.issue_command(cmd, a, clk);
        ++stats[dev.m_spec->command_names[cmd]];
        clk += dev.m_spec->command_cycles[cmd];
    }
    void refresh_if_due() {
        if (clk < next_refresh)
            return;
        AddrVec_t a{ch, 0, -1, -1, -1, -1};
        // Multibank internal accesses do not drive the external WCK bus. Drain internal array reads.
        clk = std::max({clk, done, last_local + rtp, last_store + write_restore, next_local});
        for (;;) {
            int c = dev.get_preq_command(ref, a, clk);
            while (!dev.check_timing(c, a, clk))
                ++clk;
            issue(c, a);
            if (c == ref)
                break;
        }
        clk += rfc - 1;
        sync_until = -1;
        next_refresh += refi;
    }
    void drain() {
        clk = std::max({clk, done, next_local});
        refresh_if_due();
    }
    void wait(Clk_t ticks) {
        drain();
        Clk_t target = clk + ticks;
        while (next_refresh <= target) {
            clk = std::max(clk, next_refresh);
            refresh_if_due();
        }
        clk = std::max(clk, target);
    }
    void run(const Queues &q, int op, bool local = false) {
        array<size_t, BANKS> pos{};
        size_t remaining = 0;
        for (auto &b : q)
            remaining += b.size();
        while (remaining) {
            refresh_if_due();
            AddrVec_t readyaddr;
            int readyop = -1, readybank = -1;
            array<int, BANKS> hits{};
            int nh = 0;
            for (int i = 0; i < BANKS; ++i) {
                int b = (rotation + i) % BANKS;
                if (pos[b] == q[b].size())
                    continue;
                if (publication && clk < eligible.at(publish_ids[b].at(pos[b]))) continue;
                auto a = addr(b, q[b][pos[b]]);
                int c = dev.get_preq_command(op, a, clk);
                if (c == op) {
                    if (local) {
                        auto bank = dev.node_at(a, dev.m_bank_level);
                        if (clk >= next_local && bank->check_timing(op, a, clk))
                            hits[nh++] = b;
                    } else if (clk + 1e-9 >= next_dq) {
                        int req = (clk >= sync_until) ? (op == rd ? casr : casw) : op;
                        if (dev.check_timing(req, a, clk) && (req == op || dev.check_timing(op, a, clk + 1))) {
                            readyop = req;
                            readyaddr = a;
                            readybank = b;
                            break;
                        }
                    }
                } else if (readyop < 0 && dev.check_timing(c, a, clk)) {
                    // Issue ACT1/ACT2 as an adjacent pair only when ACT2 can follow.
                    if (c == act1 && !dev.check_timing(act2, a, clk + 1))
                        continue;
                    readyop = c;
                    readyaddr = a;
                    readybank = b;
                }
            }

            // Restrict a single broadcast's allowed bank addresses, retaining the
            // original LPDDR5 address mapping and timing constraints.
            // Fixed even/odd cohorts, eight productive banks per local command.
            const auto domain = [](int bank) {
                return (bank / 4) % 2;
            };
            if (nh) {
                array<int, BANKS> accepted{};
                int kept = 0;
                for (int i = 0; i < nh; ++i) {
                    int b = hits[i], burst = q[b][pos[b]];
                    bool all = true;
                    for (int peer = 0; peer < BANKS; ++peer) {
                        if (domain(peer) != domain(b) || pos[peer] == q[peer].size()) continue;
                        if (q[peer][pos[peer]] != burst ||
                                std::find(hits.begin(), hits.begin() + nh, peer) == hits.begin() + nh) {
                            all = false;
                            break;
                        }
                    }
                    if (all) accepted[kept++] = b;
                }
                hits = accepted;
                nh = kept;
            }
            if (nh) {
                // One broadcast carries exactly one bank-local row/column address. Select
                // the fullest currently ready set. Different column offsets need separate commands.
                int best_burst = -1, best_count = 0, best_domain = -1;
                for (int j = 0; j < nh; ++j) {
                    int burst = q[hits[j]][pos[hits[j]]], count = 0;
                    for (int i = 0; i < nh; ++i)
                        count += q[hits[i]][pos[hits[i]]] == burst && domain(hits[i]) == domain(hits[j]);
                    if (count > best_count) {
                        best_count = count;
                        best_burst = burst;
                        best_domain = domain(hits[j]);
                    }
                }
                array<int, BANKS> group{};
                int n = 0;
                for (int i = 0; i < nh && n < width; ++i)
                    if (q[hits[i]][pos[hits[i]]] == best_burst && domain(hits[i]) == best_domain)
                        group[n++] = hits[i];
                for (int j = 0; j < n; ++j) {
                    int b = group[j];
                    auto a = addr(b, q[b][pos[b]++]);
                    auto bank = dev.node_at(a, dev.m_bank_level);
                    // Bank-level array timing applies to internal reads and stores.
                    // Neither uses an external column transaction or channel data transfer.
                    bank->update_timing(op, a, clk);
                    --remaining;
                }
                if (op == rd) {
                    ++stats[(gathering ? "PBGATHER_commands" : "PBMAC_commands")];
                    ++stats[std::string(gathering ? "PBGATHER_width_" : "PBMAC_width_") + std::to_string(n)];
                    stats[(gathering ? "PBGATHER_bank_bursts" : "PBMAC_bank_bursts")] += n;
                    last_local = clk;
                } else {
                    ++stats["PBSTORE_commands"];
                    ++stats["PBSTORE_width_" + std::to_string(n)];
                    stats["PBSTORE_bank_bursts"] += n;
                    last_store = clk;
                }
                rotation = (group[n - 1] + 1) % BANKS;
                next_local = clk + interval;
                ++clk;
            } else if (readyop >= 0) {
                auto when = clk;
                issue(readyop, readyaddr);
                if (readyop == act1)
                    issue(act2, readyaddr);
                if (readyop == casr || readyop == casw) {
                    when = clk;
                    issue(op, readyaddr);
                    readyop = op;
                }
                if (readyop == op) {
                    if (publication) {
                        const int id = publish_ids[readybank].at(pos[readybank]);
                        if (issued.at(id) >= 0 || when < eligible.at(id)) throw std::runtime_error("illegal publish");
                        issued[id] = when;
                        visible[id] = when + wlat;
                    }
                    ++pos[readybank];
                    --remaining;
                    next_dq = (when <= std::ceil(next_dq + 1e-9) ? next_dq : double(when)) + dq_gap;
                    done = std::max(done, when + (op == rd ? read_latency : wlat));
                }
                if (readyop == op)
                    sync_until = std::max(sync_until, when + (op == rd ? wck_read : wck_write));
                rotation = (readybank + 1) % BANKS;
            } else ++clk;
        }
        drain();
    }
    void transfer(int bytes, int op, int row_base) {
        Queues q;
        for (int i = 0; i < ceil_div(bytes, BURST); ++i)
            q[i % BANKS].push_back(row_base * ROW_BURSTS + i / BANKS);
        run(q, op);
    }

};

struct Geometry {
    int k, m, bits, split;
    int lanes, part, ktile, tiles, waves;
    Geometry(int k_, int m_, int b, int s): k(k_), m(m_), bits(b), split(s) {
        lanes = BURST * 8 / b;
        part = ceil_div(k, s);
        ktile = 8 * lanes;
        tiles = ceil_div(part, ktile);
        waves = ceil_div(m * s, CHANNELS * BANKS * REGS);
    }
    int weight_queues(Queues &q, int ch, int wave, int tile)const {
        int active = 0;
        for (int reg = 0; reg < REGS; ++reg)
            for (int bank = 0; bank < BANKS; ++bank) {
                int job = ((wave * REGS + reg) * BANKS + bank) * CHANNELS + ch;
                if (job >= m * split)
                    continue;
                int columns = std::min(part, k - (job % split) * part);
                int remaining = std::clamp(columns - tile * ktile, 0, ktile);
                int burst0 = ((wave * tiles + tile) * REGS + reg) * 8;
                for (int j = 0; j < ceil_div(remaining, lanes); ++j)
                    q[bank].push_back(burst0 + j);
                if (remaining)
                    ++active;
            }
        return active;
    }
};

int main(int argc, char **argv) {
    if (argc != 6) {
        std::cerr << "usage: row_controller DEVICE_CONFIG BITS early|bulk|frozen ROWS_PER_WRITE WAVE2_FABRIC_START_CK\n";
        return 2;
    }
    const auto cfg = Config::parse_config_file(argv[1]);
    const int bits = std::stoi(argv[2]);
    const std::string policy = argv[3];
    const int pack = std::stoi(argv[4]);
    const Clk_t earliest_second_wave = std::stoll(argv[5]);
    if ((bits != 4 && bits != 8) || (pack != 1 && pack != 8) ||
            (policy != "early" && policy != "bulk" && policy != "frozen") ||
            (pack == 1 && policy != "early") || earliest_second_wave < 0)
        throw std::invalid_argument("invalid controller configuration");
    constexpr int ck = 4, fence = 120, sw = 80; // 800 MHz: 150 ns tile fence and 100 ns mode switch.
    constexpr double external_issue_gap = 2.911865234375; // Fitted to 65.16 GB/s 256 MiB Jetson stream.
    vector<std::unique_ptr<Engine>> channels;
    for (int channel = 0; channel < CHANNELS; ++channel)
        channels.push_back(std::make_unique<Engine>(cfg, channel, 8, ck, external_issue_gap));
    Clk_t time = 0;
    Counters phases;
    auto stage = [&](const std::string & name, auto operation) {
        for (auto &channel : channels)
            operation(*channel);
        // A data/command phase completes when all participating channels have finished.
        // Keep issuing periodic refresh even on idle channels waiting for the barrier.
        Clk_t end = time;
        bool again;
        do {
            again = false;
            for (auto &channel : channels)
                end = std::max(end, channel->clk);
            for (auto &channel : channels) {
                auto &e = *channel;
                e.wait(end - e.clk);
                if (e.clk > end)
                    again = true;
            }
        } while (again);
        phases[name] += end - time;
        time = end;
    };
    // Keep bank, bus and refresh state continuous across both projections.
    constexpr int row_ii = 1, divide_ii = 4, fabric_width = 32;
    auto wait_compute = [&](const std::string & phase, int ticks) {
        stage(phase, [&](auto & e) {
            e.wait(ticks);
        });
    };
// A globally striped linear buffer starting on channel zero. Groups may have
// different sizes (e.g. the final 4-byte scale), so simulate all eight channels.
    auto buffer = [&](const std::string & phase, int bytes, int base, bool write) {
        stage(phase, [&](auto & e) {
            const int bursts = ceil_div(bytes, BURST);
            const int mine = (bursts + CHANNELS - 1 - e.ch) / CHANNELS;
            if (mine) e.transfer(mine * BURST, write ? e.wr : e.rd, base);
        });
    };

    ready.fill(-1);
    eligible.fill(-1);
    issued.fill(-1);
    visible.fill(-1);
    auto launch_output = [&](int lo, int hi) {
        stage("publish_sums_scale", [&](auto & e) {
            Queues q;
            e.publish_ids = {};
            e.publication = true;
            for (int id = lo; id < hi; ++id) {
                const int burst = id * pack / 8;
                if (burst % CHANNELS != e.ch) continue;
                const int local = burst / CHANNELS, bank = local % BANKS;
                q[bank].push_back(31400 * ROW_BURSTS + local / BANKS);
                e.publish_ids[bank].push_back(id);
            }
            e.run(q, e.wr);
            e.publication = false;
        });
    };
    stage("command", [&](auto & e) {
        e.transfer(32, e.wr, 30000);
    });
// Includes the FP32 input scale and immutable buffer addresses in the command.
    buffer("fetch_input", ceil_div(2048 * bits, 8), 29800, false);
    for (int layer = 0; layer < 2; ++layer) {
        Geometry shape(layer == 0 ? 2048 : 1638, layer == 0 ? 1664 : 2048, bits, 1);
        const auto prefix = std::string(layer == 0 ? "first_" : "second_");
        const int lane_row = layer == 0 ? 31000 : 31200;
        auto mailbox = [&](int ch, int wave) {
            Queues q;
            for (int reg = 0; reg < REGS; ++reg)
                for (int bank = 0; bank < BANKS; ++bank) {
                    const int row = ((wave * REGS + reg) * BANKS + bank) * CHANNELS + ch;
                    if (row < shape.m) q[bank].push_back(lane_row * ROW_BURSTS + wave * REGS + reg);
                }
            return q;
        };
        // Each layer keeps its entry and exit mode latency, even with one host post.
        wait_compute(prefix + "enter", sw);
        for (int w = 0; w < shape.waves; ++w) {
            for (int t = 0; t < shape.tiles; ++t) {
                const int cols = std::clamp(shape.k - t * shape.ktile, 0, shape.ktile);
                stage(prefix + "distribute", [&](auto & e) {
                    e.transfer(ceil_div(cols * bits, 8), e.wr, 30000 + layer);
                });
                stage(prefix + "gemv", [&](auto & e) {
                    Queues q;
                    shape.weight_queues(q, e.ch, w, t);
                    if (layer) for (auto &bank : q) for (int &b : bank) b += 8192 * ROW_BURSTS;
                    e.run(q, e.rd, true);
                });
                wait_compute(prefix + "fence", fence);
            }
            wait_compute(prefix + "drain", ck);
            stage(prefix + "write_lanes", [&](auto & e) {
                e.run(mailbox(e.ch, w), e.wr, true);
            });
            stage(prefix + "write_to_read_guard", [&](auto & e) {
                e.wait(std::max(Clk_t(0), e.last_store + e.write_to_read - e.clk));
            });
// One wave has 1,024 completed rows. Keep the next wave's MACs off the bank
// and command ports until all physical writes of the early policy have drained.
            if (layer && policy != "frozen") {
                stage("wave_gather", [&](auto & e) {
                    e.gathering = true;
                    e.run(mailbox(e.ch, w), e.rd, true);
                    e.gathering = false;
                });
                wait_compute("wave_exit", sw);
                const int first = w * 1024, last = first + 1024;
                const Clk_t floor = (w == 1 ? earliest_second_wave : 0);
                // This is a controller SRAM/fabric timestamp; DRAM refresh can overlap it.
                const Clk_t start = std::max(time, floor);
                std::cerr << "wave " << w << " " << time << " " << start << "\n";
                int in = first, out = first / pack;
                const int stop = last / pack;
                Clk_t t = start + 8; // the original package-fabric startup latency per invocation
                // Single shared 32B/clock port: one incoming 8-lane row word per ingress
                // beat. Each full outbound burst also consumes a slot. An older ready
                // outbound word has priority. The reducer starts when the input beat ends.
                while (in < last || out < stop) {
                    const int final_row = (out + 1) * pack - 1;
                    if (out < stop && final_row < in && ready[final_row] <= t) {
                        eligible[out++] = ++t;
                    } else if (in < last) {
                        ready[in++] = (++t) + 3;
                    } else {
                        t = std::max(t, ready[final_row]);
                    }
                }
                if (last == 2048) eligible[stop] = ++t; // hidden scale already known
                if (policy == "early") {
                    launch_output(first / pack, stop + (last == 2048));
                } else if (last == 2048) {
                    stage("wait_for_all_rows", [&](auto & e) {
                        if (e.clk < t)e.wait(t - e.clk);
                    });
                    launch_output(0, stop + 1);
                } else {
                    stage("buffer_first_wave", [&](auto & e) {
                        if (e.clk < t)e.wait(t - e.clk);
                    });
                }
                if (w + 1 < shape.waves)wait_compute("second_reenter", sw);
            }

        }
        if (layer && policy != "frozen") continue;
        stage(prefix + "gather_lanes", [&](auto & e) {
            Queues complete;
            for (int w = 0; w < shape.waves; ++w) {
                auto q = mailbox(e.ch, w);
                for (int bank = 0; bank < BANKS; ++bank)
                    complete[bank].insert(complete[bank].end(), q[bank].begin(), q[bank].end());
            }
            // Package gather is a new local row read, charged array timing and
            // broadcast slots. The data then travel on a separately charged fabric.
            e.gathering = true;
            e.run(complete, e.rd, true);
            e.gathering = false;
        });
        wait_compute(prefix + "exit", sw);
        const int rows = layer ? 2048 : 1638;
        wait_compute(prefix + "fabric", ceil_div(shape.m * 32, fabric_width) + 8);
        if (!layer) {
            // Load resident, per-row FP32 weight scales and biases once per head.
            buffer("load_scale_bias", rows * 8, 29600, false);
            // Eight-lane INT32 tree (3), convert (1), two multiplies, add, ReLU
            // and running max. Pipelined row throughput and explicit fill/drain.
            wait_compute("reduce_scale_bias_relu_peak", (rows - 1)*row_ii + 20);
            std::cerr << "hidden_max " << time << "\n";
            // Divide scalar max by Q, test zero, then divide every row by scale.
            // The packed vector is staged in SRAM; second_distribute charges every
            // padded burst to every channel for both output waves.
            wait_compute("generate_scale", 17);
            std::cerr << "scale " << time << "\n";
            wait_compute("divide_round_clip_pack", (rows - 1)*divide_ii + 20);
        } else {
            for (int row = 0; row < 2048; ++row) ready[row] = time + row + 3;
            wait_compute("horizontal_sum", (rows - 1)*row_ii + 3);
            // A single contiguous row-sum array followed by the returned scale,
            // including its physical padding and store completion.
            eligible.fill(time);
            launch_output(0, 257);
        }
    }

    for (int i = 0; i < 2048; ++i) std::cerr << "row " << i << " " << ready[i] << "\n";
    for (int i = 0; i < 2049; ++i) if (issued[i] >= 0) std::cerr << "output " << i << " " << eligible[i] << " " << issued[i] << " " << visible[i] << "\n";
    Counters total;
    for (auto &channel : channels)
        for (auto &[key, value] : channel->stats)
            total[key] += value;
    auto write_map = [](const Counters & map) {
        bool first = true;
        for (auto&[key, val] : map) {
            if (!first)
                std::cout << ",";
            first = false;
            std::cout << '"' << key << "\":" << val;
        }
    };
    std::cout << "{\"cycles\":" << time << ",\"time_us\":" << time * 0.00125 << ",\"commands\":{";
    write_map(total);
    std::cout << "},\"critical_channel_phases_ck\":{";
    write_map(phases);
    std::cout << "}}\n";
}
