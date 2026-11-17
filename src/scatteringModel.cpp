
#include "scatteringModel.hpp"

#include <cmath>
#include <complex>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <chrono>
namespace
{
    constexpr double PI = 3.14159265358979323846;

    // ------------------------------------------------------------
    // Associated Legendre polynomial P_l^m(x)
    // ------------------------------------------------------------
    double associated_legendre(
        int l,
        int m,
        double x)
    {
        if (m < 0 || m > l)
            return 0.0;

        x = std::max(-1.0, std::min(1.0, x));

        // P_m^m
        double pmm = 1.0;

        if (m > 0)
        {
            double somx2 =
                std::sqrt(
                    std::max(0.0, (1.0 - x) * (1.0 + x))
                );

            double fact = 1.0;

            for (int i = 1; i <= m; ++i)
            {
                pmm *=
                    -(fact) *
                    somx2;

                fact += 2.0;
            }
        }

        if (l == m)
            return pmm;

        // P_{m+1}^m
        double pmmp1 =
            x * (2.0 * m + 1.0) * pmm;

        if (l == m + 1)
            return pmmp1;

        // Recurrence for higher l
        double pll = 0.0;

        for (int ll = m + 2; ll <= l; ++ll)
        {
            pll =
                (
                    (2.0 * ll - 1.0) * x * pmmp1
                    - (ll + m - 1.0) * pmm
                )
                / (ll - m);

            pmm = pmmp1;
            pmmp1 = pll;
        }

        return pmmp1;
    }


    // ------------------------------------------------------------
    // Spherical harmonic Y_lm(theta, phi)
    //
    // Uses the Condon-Shortley convention.
    // ------------------------------------------------------------
    std::complex<double> spherical_harmonic(
        int l,
        int m,
        double theta,
        double phi)
    {
        if (m < 0)
        {
            const int absM = -m;

            const auto positive =
                spherical_harmonic(
                    l,
                    absM,
                    theta,
                    phi
                );

            return
                std::pow(-1.0, absM) *
                std::conj(positive);
        }

        const double x =
            std::cos(theta);

        const double P =
            associated_legendre(
                l,
                m,
                x
            );

        const double normalisation =
            std::sqrt(
                (
                    (2.0 * l + 1.0)
                    / (4.0 * PI)
                )
                *
                std::tgamma(l - m + 1.0)
                /
                std::tgamma(l + m + 1.0)
            );


        const double angle =
            static_cast<double>(m) * phi;

        return
            normalisation *
            P *
            std::complex<double>(
                std::cos(angle),
                std::sin(angle)
            );

    }


    // ------------------------------------------------------------
    // Spherical Bessel function j_l(x)
    // ------------------------------------------------------------
    double spherical_bessel_j(
    int l,
    double x
)
{
    if (l < 0)
        return 0.0;

    const double ax = std::abs(x);

    if (ax < 1.0e-12)
    {
        return l == 0 ? 1.0 : 0.0;
    }

    /*
     * Small-x power series.
     *
     * j_l(x) =
     *
     * x^l / (2l+1)!!
     *
     * times a convergent correction series.
     */
    if (ax < 1.0)
    {
        double prefactor = 1.0;

        for (int k = 1; k <= l; ++k)
        {
            prefactor *=
                x /
                static_cast<double>(2 * k + 1);
        }

        double sum = 1.0;
        double term = 1.0;
        const double x2 = x * x;

        for (int k = 1; k < 100; ++k)
        {
            term *=
                -x2 /
                (
                    2.0 *
                    static_cast<double>(k) *
                    static_cast<double>(2 * l + 2 * k + 1)
                );

            sum += term;

            if (std::abs(term) <
                std::abs(sum) * 1.0e-15)
            {
                break;
            }
        }

        return prefactor * sum;
    }

    /*
     * Stable downward recurrence.
     */
    const int nmax = l + 40;

    double jp1 = 0.0;
    double jn = 1.0;

    double jl = 0.0;
    double j0down = 0.0;

    for (int n = nmax; n >= 1; --n)
    {
        const double jm1 =
            (
                static_cast<double>(2 * n + 1) / x
            ) * jn - jp1;

        jp1 = jn;
        jn = jm1;

        if (n - 1 == l)
            jl = jm1;

        if (n - 1 == 0)
            j0down = jm1;
    }

    const double j0 =
        std::sin(x) / x;

    return jl * (j0 / j0down);
}


    // ------------------------------------------------------------
    // Multipole coefficient indexing
    //
    // l = 0:
    //   m = 0       -> 0
    //
    // l = 1:
    //   m = -1..1   -> 1..3
    //
    // l = 2:
    //   m = -2..2   -> 4..8
    // ------------------------------------------------------------
    int lm_index(
        int l,
        int m)
    {
        return l * l + l + m;
    }
}


// ============================================================================
// Existing atomic form-factor amplitudes
// ============================================================================

void ScatteringModel::compute_amplitudes(
    const std::vector<AtomData>& atoms,
    const FormFactorTable& table,
    double q)
{
    amplitudes_.clear();
    amplitudes_.reserve(atoms.size());

    for (const auto& atom : atoms)
    {
        const FormFactor* ff = nullptr;

        if (!atom.atomType.empty() &&
            table.contains_atom_type(atom.atomType))
        {
            ff =
                &table.get_atom_type(
                    atom.atomType
                );
        }
        else if (table.contains_element(atom.element))
        {
            ff =
                &table.get_element(atom.element);
        }
        else
        {
            amplitudes_.push_back(0.0);
            continue;
        }

        const double atomic =
            ff->evaluate(q);

        amplitudes_.push_back(atomic);
    }
}


const std::vector<double>&
ScatteringModel::amplitudes() const
{
    return amplitudes_;
}


const std::vector<ShellScatterer>&
ScatteringModel::shell_scatterers() const
{
    return shellScatterers_;
}


// ============================================================================
// Atomic multipoles A_lm(q)
// ============================================================================


void ScatteringModel::compute_multipoles(
    const std::vector<AtomData>& atoms,
    const FormFactorTable& table,
    const std::vector<double>& qGrid,
    int L)
{
    L_ = L;

    const int nCoefficients =
        (L + 1) * (L + 1);

    multipoles_.clear();
    multipoles_.resize(qGrid.size());

    double besselTimeMs = 0.0;
    double coefficientLoopTimeMs = 0.0;

    for (auto& coefficients : multipoles_)
    {
        coefficients.resize(
            nCoefficients,
            std::complex<double>(0.0, 0.0)
        );
    }

    // ------------------------------------------------------------
    // Calculate all spherical Bessel orders into an existing buffer.
    // The buffer is allocated once and reused for every atom/q pair.
    // ------------------------------------------------------------

    const auto sphericalBesselAll =
        [](int maxL, double x, std::vector<double>& result)
    {
        const double ax = std::abs(x);

        if (ax < 1.0e-12)
        {
            std::fill(result.begin(), result.end(), 0.0);
            result[0] = 1.0;
            return;
        }

        // Retain the existing power-series implementation for small x.
        if (ax < 1.0)
        {
            for (int l = 0; l <= maxL; ++l)
                result[l] = spherical_bessel_j(l, x);

            return;
        }

        const int nmax = maxL + 40;

        double jp1 = 0.0;
        double jn = 1.0;
        double j0down = 0.0;

        for (int n = nmax; n >= 1; --n)
        {
            const double jm1 =
                (static_cast<double>(2 * n + 1) / x) * jn - jp1;

            jp1 = jn;
            jn = jm1;

            const int order = n - 1;

            if (order <= maxL)
                result[order] = jm1;

            if (order == 0)
                j0down = jm1;
        }

        const double j0 = std::sin(x) / x;
        const double normalisation = j0 / j0down;

        for (int l = 0; l <= maxL; ++l)
            result[l] *= normalisation;
    };


    // ------------------------------------------------------------
    // Centre the molecule on its geometric centre.
    // ------------------------------------------------------------

    double cx = 0.0;
    double cy = 0.0;
    double cz = 0.0;

    if (!atoms.empty())
    {
        for (const auto& atom : atoms)
        {
            cx += atom.x;
            cy += atom.y;
            cz += atom.z;
        }

        cx /= static_cast<double>(atoms.size());
        cy /= static_cast<double>(atoms.size());
        cz /= static_cast<double>(atoms.size());
    }


    // ------------------------------------------------------------
    // Precompute spherical harmonics for every atom.
    // These depend on atom position, not q.
    //
    // Only m >= 0 is required. Negative-m harmonics are not needed
    // because their coefficients will be reconstructed afterwards.
    // ------------------------------------------------------------
    auto harmonicStart = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<std::complex<double>>> atomHarmonics(
        atoms.size(),
        std::vector<std::complex<double>>(
            nCoefficients,
            {0.0, 0.0}
        )
    );

    for (size_t ia = 0; ia < atoms.size(); ++ia)
    {
        const auto& atom = atoms[ia];

        const double x = static_cast<double>(atom.x) - cx;
        const double y = static_cast<double>(atom.y) - cy;
        const double z = static_cast<double>(atom.z) - cz;

        const double r = std::sqrt(x * x + y * y + z * z);

        double theta = 0.0;
        double phi = 0.0;

        if (r > 1e-12)
        {
            theta = std::acos(
                std::max(-1.0, std::min(1.0, z / r))
            );

            phi = std::atan2(y, x);
        }

        for (int l = 0; l <= L; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                const int index = lm_index(l, m);

                atomHarmonics[ia][index] =
                    spherical_harmonic(l, m, theta, phi);
            }
        }
    }
    auto harmonicEnd = std::chrono::high_resolution_clock::now();

    const double harmonicTimeMs =
        std::chrono::duration<double, std::milli>(
            harmonicEnd - harmonicStart
        ).count();

    // ------------------------------------------------------------
    // Allocate the Bessel buffer once.
    // It is reused for every atom and q-value.
    // ------------------------------------------------------------

    std::vector<double> bessel(L + 1, 0.0);


    // ------------------------------------------------------------
    // Precompute i^l for every angular order.
    // The values repeat in a cycle of four:
    // 1, i, -1, -i.
    // ------------------------------------------------------------

    std::vector<std::complex<double>> phases(L + 1);

    for (int l = 0; l <= L; ++l)
    {
        switch (l % 4)
        {
            case 0:
                phases[l] = {1.0, 0.0};
                break;

            case 1:
                phases[l] = {0.0, 1.0};
                break;

            case 2:
                phases[l] = {-1.0, 0.0};
                break;

            case 3:
                phases[l] = {0.0, -1.0};
                break;
        }
    }


    // ------------------------------------------------------------
    // q loop
    // ------------------------------------------------------------

    for (size_t iq = 0; iq < qGrid.size(); ++iq)
    {
        const double q = qGrid[iq];

        auto& coefficients = multipoles_[iq];


        // --------------------------------------------------------
        // Atom loop
        // --------------------------------------------------------

        for (size_t ia = 0; ia < atoms.size(); ++ia)
        {
            const auto& atom = atoms[ia];

            const double x = static_cast<double>(atom.x) - cx;
            const double y = static_cast<double>(atom.y) - cy;
            const double z = static_cast<double>(atom.z) - cz;

            const double r = std::sqrt(x * x + y * y + z * z);


            // ----------------------------------------------------
            // Select form factor.
            // ----------------------------------------------------

            const FormFactor* ff = nullptr;

            if (!atom.atomType.empty() &&
                table.contains_atom_type(atom.atomType))
            {
                ff = &table.get_atom_type(atom.atomType);
            }
            else if (table.contains_element(atom.element))
            {
                ff = &table.get_element(atom.element);
            }
            else
            {
                continue;
            }

            const double f = ff->evaluate(q);


            // ----------------------------------------------------
            // Calculate all spherical Bessel orders.
            // ----------------------------------------------------

            auto besselStart = std::chrono::high_resolution_clock::now();

            sphericalBesselAll(L, q * r, bessel);

            auto besselEnd = std::chrono::high_resolution_clock::now();

            besselTimeMs +=
                std::chrono::duration<double, std::milli>(
                    besselEnd - besselStart
                ).count();


            // ----------------------------------------------------
            // l and m loops.
            // Only calculate non-negative m.
            // ----------------------------------------------------

            auto coefficientStart = std::chrono::high_resolution_clock::now();

            for (int l = 0; l <= L; ++l)
            {
                const double jl = bessel[l];

                const std::complex<double>& phase =
                    phases[l];

                const std::complex<double> prefactor =
                    4.0 * PI * phase * f * jl;

                for (int m = 0; m <= l; ++m)
                {
                    const int index = lm_index(l, m);

                    const std::complex<double>& Y =
                        atomHarmonics[ia][index];

                    coefficients[index] +=
                        prefactor * std::conj(Y);
                }
            }

            auto coefficientEnd = std::chrono::high_resolution_clock::now();

            coefficientLoopTimeMs +=
                std::chrono::duration<double, std::milli>(
                    coefficientEnd - coefficientStart
                ).count();
        }


        // --------------------------------------------------------
        // Reconstruct negative-m coefficients.
        // This must happen after every atom has contributed.
        //
        // The (-1)^(l+m) sign accounts for the i^l phase factor
        // in the multipole coefficient definition.
        // --------------------------------------------------------

        for (int l = 0; l <= L; ++l)
        {
            for (int m = 1; m <= l; ++m)
            {
                const int positiveIndex =
                    lm_index(l, m);

                const int negativeIndex =
                    lm_index(l, -m);

                const double sign =
                    ((l + m) % 2 == 0) ? 1.0 : -1.0;

                coefficients[negativeIndex] =
                    sign * std::conj(coefficients[positiveIndex]);
            }
        }
    }


    // ------------------------------------------------------------
    // Summary
    // ------------------------------------------------------------

    std::cout
        << "Atomic multipoles calculated:\n"
        << "  Atoms: "
        << atoms.size()
        << "\n"
        << "  q points: "
        << qGrid.size()
        << "\n"
        << "  L: "
        << L
        << "\n"
        << "  coefficients per q: "
        << nCoefficients
        << "\n"
        << "  Centre: ("
        << cx << ", "
        << cy << ", "
        << cz << ")\n";

    std::cout << "[Timing] Atomic harmonic preparation: "
          << harmonicTimeMs << " ms\n";

    std::cout << "[Timing] Atomic Bessel calculations: "
            << besselTimeMs << " ms\n";

    std::cout << "[Timing] Atomic coefficient accumulation: "
            << coefficientLoopTimeMs << " ms\n";
}


// ============================================================================
// Prepare GPU multipole inputs
// ============================================================================

void ScatteringModel::prepare_multipole_gpu_inputs(
    const std::vector<AtomData>& atoms,
    int L)
{
    if (atoms.empty())
    {
        throw std::runtime_error(
            "Cannot prepare GPU multipoles: no atoms supplied."
        );
    }

    if (L < 0 || L > 64)
    {
        throw std::invalid_argument(
            "GPU multipole L must be between 0 and 64."
        );
    }

    const std::size_t atomCount = atoms.size();
    const std::size_t positiveCount =
        static_cast<std::size_t>((L + 1) * (L + 2) / 2);

    multipoleGpuPositions_.resize(atomCount * 3);
    multipoleGpuHarmonics_.resize(
        atomCount * positiveCount * 2
    );

    // Use exactly the same arithmetic-mean centre as the CPU
    // multipole implementation.
    double cx = 0.0;
    double cy = 0.0;
    double cz = 0.0;

    for (const auto& atom : atoms)
    {
        cx += atom.x;
        cy += atom.y;
        cz += atom.z;
    }

    cx /= static_cast<double>(atomCount);
    cy /= static_cast<double>(atomCount);
    cz /= static_cast<double>(atomCount);

    for (std::size_t ia = 0; ia < atomCount; ++ia)
    {
        const auto& atom = atoms[ia];

        const double x = static_cast<double>(atom.x) - cx;
        const double y = static_cast<double>(atom.y) - cy;
        const double z = static_cast<double>(atom.z) - cz;

        const double r = std::sqrt(x * x + y * y + z * z);

        multipoleGpuPositions_[ia * 3 + 0] =
            static_cast<float>(x);

        multipoleGpuPositions_[ia * 3 + 1] =
            static_cast<float>(y);

        multipoleGpuPositions_[ia * 3 + 2] =
            static_cast<float>(z);

        double theta = 0.0;
        double phi = 0.0;

        if (r > 1.0e-12)
        {
            theta = std::acos(
                std::max(-1.0, std::min(1.0, z / r))
            );

            phi = std::atan2(y, x);
        }

        for (int l = 0; l <= L; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                const std::size_t packedIndex =
                    static_cast<std::size_t>(
                        l * (l + 1) / 2 + m
                    );

                const std::complex<double> Y =
                    spherical_harmonic(l, m, theta, phi);

                const std::size_t outputIndex =
                    (packedIndex * atomCount + ia) * 2;

                multipoleGpuHarmonics_[outputIndex + 0] =
                    static_cast<float>(Y.real());

                multipoleGpuHarmonics_[outputIndex + 1] =
                    static_cast<float>(Y.imag());
            }
        }
    }

    multipoleGpuL_ = L;
    multipoleGpuAtomCount_ = atomCount;

    std::cout
        << "GPU multipole inputs prepared:\n"
        << "  Atoms: " << atomCount << "\n"
        << "  L: " << L << "\n"
        << "  Positive-m coefficients per atom: "
        << positiveCount << "\n"
        << "  Position floats: "
        << multipoleGpuPositions_.size() << "\n"
        << "  Harmonic floats: "
        << multipoleGpuHarmonics_.size() << "\n";
}


// ============================================================================
// GPU multipole input accessors
// ============================================================================

const std::vector<float>&
ScatteringModel::multipole_gpu_positions() const
{
    return multipoleGpuPositions_;
}


const std::vector<float>&
ScatteringModel::multipole_gpu_harmonics() const
{
    return multipoleGpuHarmonics_;
}


// ============================================================================
// Store GPU-calculated positive-m coefficients
// ============================================================================

void ScatteringModel::set_multipoles_from_positive(
    const std::vector<float>& coefficients,
    std::size_t qCount,
    int L)
{
    if (L < 0 || L > 64)
    {
        throw std::invalid_argument(
            "Invalid L supplied for GPU multipoles."
        );
    }

    if (multipoleGpuL_ != L)
    {
        throw std::runtime_error(
            "GPU multipole L does not match prepared input L."
        );
    }

    if (multipoleGpuAtomCount_ == 0)
    {
        throw std::runtime_error(
            "GPU multipole inputs have not been prepared."
        );
    }

    const std::size_t positiveCount =
        static_cast<std::size_t>((L + 1) * (L + 2) / 2);

    const std::size_t fullCount =
        static_cast<std::size_t>((L + 1) * (L + 1));

    const std::size_t expectedSize =
        qCount * positiveCount * 2;

    if (coefficients.size() != expectedSize)
    {
        throw std::runtime_error(
            "GPU multipole coefficient array has the wrong size."
        );
    }

    multipoles_.assign(
        qCount,
        std::vector<std::complex<double>>(
            fullCount,
            {0.0, 0.0}
        )
    );

    for (std::size_t iq = 0; iq < qCount; ++iq)
    {
        auto& row = multipoles_[iq];

        for (int l = 0; l <= L; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                const std::size_t packedIndex =
                    static_cast<std::size_t>(
                        l * (l + 1) / 2 + m
                    );

                const std::size_t inputIndex =
                    (iq * positiveCount + packedIndex) * 2;

                const std::complex<double> value(
                    coefficients[inputIndex + 0],
                    coefficients[inputIndex + 1]
                );

                if (!std::isfinite(value.real()) ||
                    !std::isfinite(value.imag()))
                {
                    throw std::runtime_error(
                        "GPU multipoles contain a non-finite coefficient."
                    );
                }

                const int positiveFullIndex =
                    lm_index(l, m);

                row[positiveFullIndex] = value;

                // Reconstruct negative m using the existing
                // convention from compute_multipoles().
                if (m > 0)
                {
                    const int negativeFullIndex =
                        lm_index(l, -m);

                    const double sign =
                        ((l + m) % 2 == 0) ? 1.0 : -1.0;

                    row[negativeFullIndex] =
                        sign * std::conj(value);
                }
            }
        }
    }

    L_ = L;

    std::cout
        << "GPU atomic multipoles stored:\n"
        << "  q points: " << qCount << "\n"
        << "  L: " << L << "\n"
        << "  Full coefficients per q: " << fullCount << "\n";
}


// ============================================================================
// Intensity reconstructed from atomic multipoles
// ============================================================================

double ScatteringModel::intensity_from_multipoles(
    size_t qIndex,
    int maxL
) const
{
    if (qIndex >= multipoles_.size())
    {
        throw std::out_of_range(
            "Multipole q index out of range"
        );
    }

    if (maxL < 0)
    {
        throw std::invalid_argument(
            "Multipole L must be non-negative"
        );
    }

    if (maxL > L_)
    {
        throw std::invalid_argument(
            "Requested multipole L exceeds calculated L"
        );
    }

    double intensity = 0.0;

    for (int l = 0; l <= maxL; ++l)
    {
        for (int m = -l; m <= l; ++m)
        {
            const int index =
                lm_index(l, m);

            intensity +=
                std::norm(
                    multipoles_[qIndex][index]
                );
        }
    }

    return intensity / (4.0 * M_PI);
}

double ScatteringModel::combined_intensity_from_multipoles(
    size_t qIndex,
    int maxL,
    const std::vector<
        std::vector<std::complex<double>>
    >& excludedVolumeCoefficients,
    double solventDensity,
    const std::vector<
        std::vector<std::complex<double>>
    >& hydrationCoefficients,
    double shellContrast
) const
{
    if (qIndex >= multipoles_.size() ||
        qIndex >= excludedVolumeCoefficients.size() ||
        qIndex >= hydrationCoefficients.size())
    {
        throw std::out_of_range(
            "Combined intensity q index out of range"
        );
    }

    if (maxL < 0 || maxL > L_)
    {
        throw std::invalid_argument(
            "Invalid L for combined intensity"
        );
    }

    const auto& atomic = multipoles_[qIndex];
    const auto& excluded = excludedVolumeCoefficients[qIndex];
    const auto& hydration = hydrationCoefficients[qIndex];

    const std::size_t requiredCoefficients =
        static_cast<std::size_t>((maxL + 1) * (maxL + 1));

    if (atomic.size() < requiredCoefficients ||
        excluded.size() < requiredCoefficients ||
        hydration.size() < requiredCoefficients)
    {
        throw std::runtime_error(
            "Insufficient multipole coefficients for combined intensity"
        );
    }

    if (qIndex == 0)
    {
        double atomicNorm = 0.0;
        double excludedNorm = 0.0;
        double hydrationNorm = 0.0;
        double combinedNorm = 0.0;

        for (int l = 0; l <= maxL; ++l)
        {
            for (int m = -l; m <= l; ++m)
            {
                const std::size_t index =
                    static_cast<std::size_t>(lm_index(l, m));

                const auto a = atomic[index];
                const auto v = solventDensity * excluded[index];
                const auto b = shellContrast * hydration[index];
                const auto total = a - v + b;
                if (l == 0 && m == 0)
                {
                    std::cout << "A00: " << a
                            << "\nV00 (scaled): " << v
                            << "\nB00 (scaled): " << b
                            << "\nTotal C00: " << total
                            << '\n';
                }
                atomicNorm += std::norm(a);
                excludedNorm += std::norm(v);
                hydrationNorm += std::norm(b);
                combinedNorm += std::norm(total);
            }
        }

        std::cout << "\n=== COEFFICIENT-LEVEL DIAGNOSTIC ===\n";
        std::cout << "qIndex: " << qIndex << '\n';
        std::cout << "maxL: " << maxL << '\n';
        std::cout << "Atomic intensity: "
                << atomicNorm / (4.0 * PI) << '\n';
        std::cout << "Scaled excluded-volume intensity: "
                << excludedNorm / (4.0 * PI) << '\n';
        std::cout << "Scaled hydration intensity: "
                << hydrationNorm / (4.0 * PI) << '\n';
        std::cout << "Combined intensity: "
                << combinedNorm / (4.0 * PI) << '\n';
        std::cout << "===================================\n";
    }

    double intensity = 0.0;

    for (int l = 0; l <= maxL; ++l)
    {
        for (int m = -l; m <= l; ++m)
        {
            const std::size_t index =
                static_cast<std::size_t>(lm_index(l, m));

            const std::complex<double> total =
                atomic[index]
                - solventDensity * excluded[index]
                + shellContrast * hydration[index];

            intensity += std::norm(total);
        }
    }

    return intensity / (4.0 * PI);
}


// ============================================================================
// Multipole accessor
// ============================================================================

const std::vector<
    std::vector<std::complex<double>>
>&
ScatteringModel::multipoles() const
{
    return multipoles_;
}
