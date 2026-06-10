#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

namespace {

constexpr size_t kBlockDoubles = 1u << 20;
constexpr double kDefaultTolerance = 1e-9;

void print_usage(const char* program_name) {
    cerr
        << "Usage:\n"
        << "  " << program_name << " input.bin output.bin [tolerance]\n\n"
        << "Arguments:\n"
        << "  input.bin    Reference raw binary file\n"
        << "  output.bin   Produced raw binary file\n"
        << "  tolerance    Optional absolute error tolerance (default: "
        << kDefaultTolerance << ")\n";
}

bool file_size_bytes(const string& path, uint64_t& size_bytes) {
    ifstream file(path, ios::binary | ios::ate);

    if (!file) {
        return false;
    }

    const streampos end = file.tellg();

    if (end < 0) {
        return false;
    }

    size_bytes = static_cast<uint64_t>(end);
    return true;
}

bool read_block(ifstream& file, vector<double>& buffer, size_t count) {
    file.read(
        reinterpret_cast<char*>(buffer.data()),
        static_cast<streamsize>(count * sizeof(double))
    );

    return file.gcount() == static_cast<streamsize>(count * sizeof(double));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    const string reference_path = argv[1];
    const string produced_path = argv[2];

    double tolerance = kDefaultTolerance;

    if (argc == 4) {
        try {
            tolerance = stod(argv[3]);
        } catch (...) {
            cerr << "Invalid tolerance: " << argv[3] << '\n';
            return EXIT_FAILURE;
        }

        if (tolerance < 0.0) {
            cerr << "Tolerance must be non-negative\n";
            return EXIT_FAILURE;
        }
    }

    uint64_t reference_size = 0;
    uint64_t produced_size = 0;

    if (!file_size_bytes(reference_path, reference_size)) {
        cerr << "Failed to open reference file: " << reference_path << '\n';
        return EXIT_FAILURE;
    }

    if (!file_size_bytes(produced_path, produced_size)) {
        cerr << "Failed to open produced file: " << produced_path << '\n';
        return EXIT_FAILURE;
    }

    if (reference_size != produced_size) {
        cerr << "File sizes differ:\n";
        cerr << "  reference: " << reference_size << " bytes\n";
        cerr << "  produced:  " << produced_size << " bytes\n";
        return EXIT_FAILURE;
    }

    if (reference_size % sizeof(double) != 0) {
        cerr << "Reference file size is not a multiple of sizeof(double)\n";
        return EXIT_FAILURE;
    }

    ifstream reference_file(reference_path, ios::binary);
    ifstream produced_file(produced_path, ios::binary);

    if (!reference_file || !produced_file) {
        cerr << "Failed to open one of the files for reading\n";
        return EXIT_FAILURE;
    }

    vector<double> reference_buffer(kBlockDoubles);
    vector<double> produced_buffer(kBlockDoubles);

    const uint64_t total_values = reference_size / sizeof(double);

    uint64_t compared_values = 0;
    double sum_abs_error = 0.0;
    double max_abs_error = 0.0;

    while (compared_values < total_values) {
        const size_t chunk = static_cast<size_t>(
            min<uint64_t>(kBlockDoubles, total_values - compared_values)
        );

        if (!read_block(reference_file, reference_buffer, chunk) ||
            !read_block(produced_file, produced_buffer, chunk)) {
            cerr << "Unexpected end of file while reading blocks\n";
            return EXIT_FAILURE;
        }

        for (size_t i = 0; i < chunk; ++i) {
            const double diff = abs(reference_buffer[i] - produced_buffer[i]);

            sum_abs_error += diff;
            max_abs_error = max(max_abs_error, diff);
        }

        compared_values += chunk;
    }

    const double mean_abs_error = (total_values == 0)
        ? 0.0
        : sum_abs_error / static_cast<double>(total_values);

    cout << fixed << setprecision(12);
    cout << "Compared values: " << total_values << '\n';
    cout << "Max abs error:   " << max_abs_error << '\n';
    cout << "Mean abs error:  " << mean_abs_error << '\n';
    cout << "Tolerance:       " << tolerance << '\n';

    if (max_abs_error > tolerance) {
        cerr << "Checker result: FAIL\n";
        return EXIT_FAILURE;
    }

    cout << "Checker result: PASS\n";
    return EXIT_SUCCESS;
}