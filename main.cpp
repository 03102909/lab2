// Compiler: g++ 15.2.0

#include <iostream>
#include <thread>
#include <execution>
#include <vector>
#include <chrono>
#include <format>
#include <random>
#include <numeric>
#include <algorithm>
#include <map>

using namespace std;
using namespace std::chrono;

template <typename F>
auto time_it(F &&f)
{
    auto start = system_clock::now();
    f();
    auto stop = system_clock::now();
    auto duration = stop - start;

    return duration;
}

template<typename Duration>
void print_duration(Duration duration) {
    if (duration > 100000ns)
        cout << format("{:%S}", duration) << endl;
    else
        cout << duration << endl;
}

template<typename Policy, typename F>
void test_policy(Policy policy, vector<double>& numbers, vector<double>& res, F f) {
    print_duration(time_it([&]() {
        exclusive_scan(policy, numbers.begin(), numbers.end(), res.begin(), 0.0, f);
    }));
}

template<typename F>
void diff_policies(vector<double>& numbers, vector<double>& res, F f) {
    cout << "Sequenced: ";
    test_policy(execution::seq, numbers, res, f);

    cout << "Parallel: ";
    test_policy(execution::par, numbers, res, f);

    cout << "Parallel unsequenced: ";
    test_policy(execution::par_unseq, numbers, res, f);

    cout << "Unsequenced: ";
    test_policy(execution::unseq, numbers, res, f);
}

template<typename F>
void own_algorithm(const int k, vector<double>& numbers, vector<double>& res, F f) {
    const size_t part_size = (numbers.size() + k - 1) / k;
    vector<double> offsets(k);
    vector<thread> threads;

    auto part_sum = [&](int i) {
        size_t start = i * part_size;
        size_t end = min(start + part_size, numbers.size());

        if (start >= end) {
            offsets[i] = 0.0;
        } else {
            offsets[i] = accumulate(numbers.begin() + start, numbers.begin() + end, 0.0, f);
        }
    };

    for (int i = 0; i < k; ++i) threads.emplace_back(part_sum, i);
    for (auto& t : threads) t.join();

    exclusive_scan(offsets.begin(), offsets.end(), offsets.begin(), 0.0, f);

    threads.clear();
    auto part_scan = [&](int i) {
        size_t start = i * part_size;
        size_t end = min(start + part_size, numbers.size());

        exclusive_scan(numbers.begin() + start, numbers.begin() + end, res.begin() + start, 0.0, f);

        double offset_val = offsets[i];
        for (size_t j = start; j < end; ++j) {
            res[j] = f(res[j], offset_val);
        }
    };

    for (int i = 0; i < k; ++i) threads.emplace_back(part_scan, i);
    for (auto& t : threads) t.join();
}

int main() {
    vector<long long> SIZES = {100000, 1000000, 10000000};
    auto threads = thread::hardware_concurrency();

    auto simple_operation = [](double a, double b) {
        return a + b;
    };
    auto complex_operation = [](double a, double b) {
        return a + log(abs(b) + 1.0) * sin(b);
    };

    random_device r;
    seed_seq seeds{r(), r(), r(), r(), r(), r()};
    mt19937 e(seeds);
    uniform_real_distribution<double> i(-10, 10);

    for (auto size : SIZES) {
        vector<double> numbers(size);
        vector<double> res(size);

        for (auto &num : numbers) num = i(e);

        cout << "       Container size: " << size << endl;
        cout << endl;

        cout << "   No policy, simple operation" << endl;
        print_duration(time_it([&]() {
            exclusive_scan(numbers.begin(), numbers.end(), res.begin(), 0.0, simple_operation);
        }));
        cout << "   No policy, complex operation" << endl;
        print_duration(time_it([&]() {
            exclusive_scan(numbers.begin(), numbers.end(), res.begin(), 0.0, complex_operation);
        }));

        cout << endl;

        cout << "   Different policies, simple operation" << endl;
        diff_policies(numbers, res, simple_operation);
        cout << "   Different policies, complex operation" << endl;
        diff_policies(numbers, res, complex_operation);

        cout << endl;

        vector<int> k_values = {2, 4, 8, 12, 16, 24, 32, 64};

        cout << "   Own algorithm, simple operation" << endl;
        cout << "k\tTime (s)" << endl;
        map<int, system_clock::duration> simple_results;
        for (int k : k_values) {
            cout << k << "\t";

            auto duration = time_it([&]() {
                own_algorithm(k, numbers, res, simple_operation);
            });

            print_duration(duration);
            simple_results[k] = duration;
        }

        cout << "   Own algorithm, complex operation" << endl;
        cout << "k\tTime (s)" << endl;
        map<int, system_clock::duration> complex_results;
        for (int k : k_values) {
            cout << k << "\t";

            auto duration = time_it([&]() {
                own_algorithm(k, numbers, res, complex_operation);
            });

            print_duration(duration);
            complex_results[k] = duration;
        }

        cout << endl;

        auto best_simple = min_element(simple_results.begin(), simple_results.end(),
                                                        [](const auto& a, const auto& b) { return a.second < b.second; });
        auto best_complex = min_element(complex_results.begin(), complex_results.end(),
                                                        [](const auto& a, const auto& b) { return a.second < b.second; });

        cout << "Hardware threads: " << threads << endl;
        cout << "Best k (simple operation): " << best_simple->first << endl;
        cout << "Best k (complex operation): " << best_complex->first << endl;
        cout << "Best simple k / threads ratio: " << (double)best_simple->first / threads << endl;
        cout << "Best complex k / threads ratio: " << (double)best_complex->first / threads << endl;
    }

    return 0;
}
