// FP64 SPD inverse for the bounded EASE bank. No BLAS/LAPACK dependency.
// A = L L^T, T = L^-1, inverse = T^T T.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: solver n input output");
        const int n = std::stoi(argv[1]);
        if (n < 1 || n > 6000) throw std::runtime_error("unsupported matrix size");
        const size_t size = size_t(n) * n;
        std::vector<double> a(size), t(size, 0.0), p(size), col(n);
        std::ifstream in(argv[2], std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(a.data()), size * sizeof(double))
            || in.peek() != EOF) throw std::runtime_error("invalid matrix input");
        // In-place right-looking lower Cholesky; each row update is independent.
        for (int k = 0; k < n; ++k) {
            double pivot = a[size_t(k)*n+k];
            if (!(pivot > 0.0) || !std::isfinite(pivot))
                throw std::runtime_error("matrix is not SPD at pivot " + std::to_string(k));
            const double d = std::sqrt(pivot);
            a[size_t(k)*n+k]=d;
            #pragma omp parallel for schedule(static)
            for (int i=k+1;i<n;++i) {
                col[i]=a[size_t(i)*n+k]/d;
                a[size_t(i)*n+k]=col[i];
            }
            #pragma omp parallel for schedule(guided)
            for (int i=k+1;i<n;++i) {
                double* row = a.data()+size_t(i)*n;
                const double f=col[i];
                #pragma omp simd
                for (int j=k+1;j<=i;++j) row[j]-=f*col[j];
            }
        }
        // Store each column of L^-1 contiguously as a row of t.
        #pragma omp parallel for schedule(guided)
        for (int j=0;j<n;++j) {
            double* x=t.data()+size_t(j)*n;
            x[j]=1.0/a[size_t(j)*n+j];
            for (int i=j+1;i<n;++i) {
                const double* row=a.data()+size_t(i)*n;
                double s=0.0;
                #pragma omp simd reduction(+:s)
                for (int k=j;k<i;++k) s+=row[k]*x[k];
                x[i]=-s/row[i];
            }
        }
        #pragma omp parallel for schedule(guided)
        for (int i=0;i<n;++i) {
            const double* x=t.data()+size_t(i)*n;
            for (int j=0;j<=i;++j) {
                const double* y=t.data()+size_t(j)*n;
                double s=0.0;
                #pragma omp simd reduction(+:s)
                for (int k=i;k<n;++k) s+=x[k]*y[k];
                p[size_t(i)*n+j]=p[size_t(j)*n+i]=s;
            }
        }
        std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(p.data()),size*sizeof(double));
        out.close();
        if (!out) throw std::runtime_error("failed writing inverse");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
