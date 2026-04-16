#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <random>
#include <chrono>
#include <map>
#include <set>
#include <deque>
#include <iomanip>

using namespace std;

// ======================
// CẤU TRÚC DỮ LIỆU
// ======================
struct ToaDo { double x, y; };
vector<ToaDo> DanhSachToaDo;
vector<int> NhuCauKhachHang;
int SucChuaXe;
vector<vector<double>> MaTranKhoangCach;
int SoLuongDiem;
vector<int> KhachHangThuHaiGanNhat;

mt19937 BoSinhSoNgauNhien(chrono::steady_clock::now().time_since_epoch().count());

// ======================
// ĐỌC FILE VRP
// ======================
bool DocFileVRP(string duong_dan) {
    ifstream file(duong_dan);
    if (!file.is_open()) return false;
    string dong;
    bool dang_doc_toado = false, dang_doc_nhucau = false;
    DanhSachToaDo.clear();
    NhuCauKhachHang.clear();
    while (getline(file, dong)) {
        if (dong.find("CAPACITY") != string::npos) {
            size_t vi_tri = dong.find(":");
            if (vi_tri == string::npos) vi_tri = dong.find(" ");
            SucChuaXe = stoi(dong.substr(vi_tri + 1));
        } else if (dong.find("NODE_COORD_SECTION") != string::npos) {
            dang_doc_toado = true; dang_doc_nhucau = false; continue;
        } else if (dong.find("DEMAND_SECTION") != string::npos) {
            dang_doc_nhucau = true; dang_doc_toado = false; continue;
        } else if (dong.find("DEPOT_SECTION") != string::npos || dong.find("EOF") != string::npos) break;
        stringstream ss(dong);
        int id;
        if (dang_doc_toado) {
            double x, y;
            if (ss >> id >> x >> y) DanhSachToaDo.push_back({x, y});
        } else if (dang_doc_nhucau) {
            int d;
            if (ss >> id >> d) NhuCauKhachHang.push_back(d);
        }
    }
    SoLuongDiem = DanhSachToaDo.size();
    if (SoLuongDiem == 0) return false;
    MaTranKhoangCach.assign(SoLuongDiem, vector<double>(SoLuongDiem));
    for (int i = 0; i < SoLuongDiem; ++i) {
        for (int j = 0; j < SoLuongDiem; ++j) {
            MaTranKhoangCach[i][j] = round(sqrt(pow(DanhSachToaDo[i].x - DanhSachToaDo[j].x, 2) + 
                                                pow(DanhSachToaDo[i].y - DanhSachToaDo[j].y, 2)));
        }
    }
    KhachHangThuHaiGanNhat.assign(SoLuongDiem, 0);
    for (int i = 1; i < SoLuongDiem; ++i) {
        vector<pair<double, int>> kc;
        for (int j = 1; j < SoLuongDiem; ++j) if (i != j) kc.push_back({MaTranKhoangCach[i][j], j});
        sort(kc.begin(), kc.end());
        KhachHangThuHaiGanNhat[i] = (kc.size() > 1) ? kc[1].second : kc[0].second;
    }
    return true;
}

// ======================
// HÀM TỐI ƯU CỤC BỘ (2-OPT)
// ======================
void ToiUu2Opt(vector<int>& lt) {
    bool improve = true;
    while (improve) {
        improve = false;
        for (int i = 1; i < (int)lt.size() - 2; ++i) {
            for (int j = i + 1; j < (int)lt.size() - 1; ++j) {
                double old_d = MaTranKhoangCach[lt[i-1]][lt[i]] + MaTranKhoangCach[lt[j]][lt[j+1]];
                double new_d = MaTranKhoangCach[lt[i-1]][lt[j]] + MaTranKhoangCach[lt[i]][lt[j+1]];
                if (new_d < old_d - 0.0001) {
                    reverse(lt.begin() + i, lt.begin() + j + 1);
                    improve = true;
                }
            }
        }
    }
}

// ======================
// TÍNH TOÁN CHI PHÍ (VỚI HÀM PHẠT)
// ======================
double TinhChiPhi(const vector<vector<int>>& routes, double k_penalty) {
    double total_dist = 0;
    double total_penalty = 0;
    for (const auto& r : routes) {
        int load = 0;
        for (size_t i = 0; i < r.size() - 1; ++i) {
            total_dist += MaTranKhoangCach[r[i]][r[i+1]];
            load += NhuCauKhachHang[r[i]];
        }
        total_penalty += max(0, load - SucChuaXe);
    }
    return total_dist + k_penalty * total_penalty;
}

// ======================
// KHỞI TẠO THEO BÀI BÁO (NN + RANDOM START)
// ======================
vector<vector<int>> KhoiTaoTheoBaiBao() {
    vector<int> unvisited;
    for (int i = 1; i < SoLuongDiem; ++i) unvisited.push_back(i);
    vector<vector<int>> routes;
    while (!unvisited.empty()) {
        vector<int> r = {0};
        int load = 0;
        uniform_int_distribution<int> d(0, unvisited.size() - 1);
        int idx = d(BoSinhSoNgauNhien);
        int cur = unvisited[idx];
        r.push_back(cur); load += NhuCauKhachHang[cur];
        unvisited.erase(unvisited.begin() + idx);
        while (true) {
            int best = -1, best_idx = -1; double min_d = 1e18;
            for (size_t i = 0; i < unvisited.size(); ++i) {
                if (load + NhuCauKhachHang[unvisited[i]] <= SucChuaXe) {
                    if (MaTranKhoangCach[cur][unvisited[i]] < min_d) {
                        min_d = MaTranKhoangCach[cur][unvisited[i]];
                        best = unvisited[i]; best_idx = i;
                    }
                }
            }
            if (best == -1) break;
            r.push_back(best); load += NhuCauKhachHang[best]; cur = best;
            unvisited.erase(unvisited.begin() + best_idx);
        }
        r.push_back(0);
        ToiUu2Opt(r);
        routes.push_back(r);
    }
    return routes;
}

// ======================
// TOÁN TỬ RELOCATION (STAGE 1-4)
// ======================
vector<vector<int>> RelocationProcedure(vector<vector<int>> current) {
    if (current.empty()) return current;
    vector<double> route_costs;
    double sum_costs = 0;
    for (const auto& r : current) {
        double d = 0;
        for (size_t i = 0; i < r.size() - 1; ++i) d += MaTranKhoangCach[r[i]][r[i+1]];
        route_costs.push_back(d);
        sum_costs += d;
    }
    vector<int> selected_nodes;
    for (int k = 0; k < (int)current.size(); ++k) {
        uniform_real_distribution<double> dr(0, sum_costs);
        double rnd = dr(BoSinhSoNgauNhien);
        double cur_s = 0; int r_idx = 0;
        for (size_t i = 0; i < route_costs.size(); ++i) {
            cur_s += route_costs[i];
            if (cur_s >= rnd) { r_idx = i; break; }
        }
        if (current[r_idx].size() > 2) {
            uniform_int_distribution<int> dn(1, current[r_idx].size() - 2);
            selected_nodes.push_back(current[r_idx][dn(BoSinhSoNgauNhien)]);
        }
    }
    for (int node : selected_nodes) {
        int target = KhachHangThuHaiGanNhat[node];
        int r_src = -1, p_src = -1, r_dst = -1;
        for (int r = 0; r < (int)current.size(); ++r) {
            for (int p = 0; p < (int)current[r].size(); ++p) {
                if (current[r][p] == node) { r_src = r; p_src = p; }
                if (current[r][p] == target) { r_dst = r; }
            }
        }
        if (r_src != -1 && r_dst != -1 && r_src != r_dst) {
            current[r_src].erase(current[r_src].begin() + p_src);
            int best_p = 1; double min_inc = 1e18;
            for (int p = 1; p < (int)current[r_dst].size(); ++p) {
                double inc = MaTranKhoangCach[current[r_dst][p-1]][node] + 
                             MaTranKhoangCach[node][current[r_dst][p]] - 
                             MaTranKhoangCach[current[r_dst][p-1]][current[r_dst][p]];
                if (inc < min_inc) { min_inc = inc; best_p = p; }
            }
            current[r_dst].insert(current[r_dst].begin() + best_p, node);
            ToiUu2Opt(current[r_src]);
            ToiUu2Opt(current[r_dst]);
        }
    }
    return current;
}

// ======================
// TABU SEARCH + ALNS (HÀM CHÍNH)
// ======================
size_t HashSol(const vector<vector<int>>& sol) {
    size_t h = 0;
    for (const auto& r : sol) {
        for (int n : r) h ^= hash<int>{}(n) + 0x9e3779b9 + (h << 6) + (h >> 2);
    }
    return h;
}

vector<vector<int>> GiaiThuatBaiBao(vector<vector<int>> current) {
    vector<vector<int>> best_global = current;
    double best_dist_global = TinhChiPhi(best_global, 0);
    deque<size_t> tabu_solutions;
    int tabu_tenure = 50;
    double k_penalty = 100.0;
    int iterations = 4000;
    for (int iter = 0; iter < iterations; ++iter) {
        vector<vector<int>> best_neighbor;
        double min_penalized_cost = 1e20;
        for (int n = 0; n < 150; ++n) {
            vector<vector<int>> neighbor = RelocationProcedure(current);
            double dist = TinhChiPhi(neighbor, 0);
            double penalized = TinhChiPhi(neighbor, k_penalty);
            size_t h = HashSol(neighbor);
            bool is_tabu = false;
            for (auto th : tabu_solutions) if (th == h) { is_tabu = true; break; }
            if (!is_tabu || dist < best_dist_global - 0.0001) {
                if (penalized < min_penalized_cost) {
                    min_penalized_cost = penalized;
                    best_neighbor = neighbor;
                }
            }
        }
        if (best_neighbor.empty()) break;
        current = best_neighbor;
        tabu_solutions.push_back(HashSol(current));
        if (tabu_solutions.size() > (size_t)tabu_tenure) tabu_solutions.pop_front();
        double cur_dist = TinhChiPhi(current, 0);
        bool feasible = true;
        for (const auto& r : current) {
            int load = 0; for (int n : r) load += NhuCauKhachHang[n];
            if (load > SucChuaXe) { feasible = false; break; }
        }
        if (feasible && cur_dist < best_dist_global - 0.0001) {
            best_dist_global = cur_dist;
            best_global = current;
        }
        if (iter % 20 == 0) {
            if (feasible) k_penalty *= 0.85; else k_penalty *= 1.15;
            k_penalty = max(10.0, min(k_penalty, 5000.0));
        }
    }
    return best_global;
}

// ======================
// HIỂN THỊ KẾT QUẢ
// ======================
void InKetQua(const vector<vector<int>>& routes, double cost, double time, string file) {
    cout << "\n" << string(60, '=') << endl;
    cout << "           KET QUA TOI UU CVRP (THEO BAI BAO)             " << endl;
    cout << string(60, '=') << endl;
    cout << left << setw(20) << "File du lieu:" << file << endl;
    cout << left << setw(20) << "Tong quang duong:" << cost << endl;
    cout << left << setw(20) << "So luong tuyen:" << routes.size() << endl;
    cout << left << setw(20) << "Thoi gian chay:" << fixed << setprecision(2) << time << " giay" << endl;
    cout << string(60, '-') << endl;
    
    for (size_t i = 0; i < routes.size(); ++i) {
        int load = 0;
        for (int node : routes[i]) load += NhuCauKhachHang[node];
        cout << "[Tuyen #" << setw(2) << i + 1 << "] Tải: " << setw(3) << load << "/" << SucChuaXe << " | Lo trinh: ";
        for (size_t j = 0; j < routes[i].size(); ++j) {
            cout << routes[i][j] << (j == routes[i].size() - 1 ? "" : " -> ");
        }
        cout << endl;
    }
    cout << string(60, '=') << endl;
}

int main(int argc, char* argv[]) {
    string file_name;
    if (argc > 1) {
        file_name = argv[1];
    } else {
        cout << "Nhap ten file .vrp (vi du: A-n32-k5.vrp): ";
        cin >> file_name;
    }

    if (!DocFileVRP(file_name)) {
        cerr << "[-] Loi: Khong the doc file " << file_name << endl;
        return 1;
    }

    int so_lan_chay = 20; 
    vector<vector<int>> best_global_sol;
    double best_ever_cost = 1e18;
    
    auto start_time = chrono::steady_clock::now();
    cout << "\n[*] Dang thuc thi " << so_lan_chay << " lan khoi chay de tim ket qua tot nhat cho " << file_name << "..." << endl;

    for (int i = 0; i < so_lan_chay; ++i) {
        auto sol = KhoiTaoTheoBaiBao();
        sol = GiaiThuatBaiBao(sol);
        double cost = TinhChiPhi(sol, 0);
        
        if (cost < best_ever_cost) {
            best_ever_cost = cost;
            best_global_sol = sol;
            cout << "[+] Lan " << setw(2) << i + 1 << ": Tim thay ky luc moi = " << best_ever_cost << endl;
        }
    }

    auto end_time = chrono::steady_clock::now();
    double duration = chrono::duration<double>(end_time - start_time).count();

    InKetQua(best_global_sol, best_ever_cost, duration, file_name);

    return 0;
}
