#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "driver/errors.hpp"
#include "host_api/benchmark_options.hpp"
#include "host_api/benchmark_report.hpp"
#include "host_api/benchmark_runner.hpp"
#include "host_api/cli.hpp"

int main(int argc, char* argv[]) {
    try {
        std::vector<std::string> arguments;
        if (argc > 1) {
            arguments.reserve(static_cast<std::size_t>(argc - 1));
            for (int index = 1; index < argc; ++index) {
                arguments.emplace_back(argv[index]);
            }
        }
        const cross_entropy::BenchmarkOptions options =
            cross_entropy::parse_benchmark_options(arguments);
        const cross_entropy::BenchmarkResult result =
            cross_entropy::run_benchmark(options);
        std::cout << cross_entropy::format_benchmark_text(result);
        if (!options.csv_path.empty()) {
            cross_entropy::write_benchmark_csv(options.csv_path, result);
        }
        return 0;
    } catch (const cross_entropy::CrossEntropyError& error) {
        std::cerr << error.what() << '\n';
        return cross_entropy::exit_code_for(error.code());
    } catch (const std::exception& error) {
        std::cerr << "cross_entropy_bench: " << error.what() << '\n';
        return 1;
    }
}
