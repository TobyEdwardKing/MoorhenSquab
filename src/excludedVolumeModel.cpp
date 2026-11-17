
#include "excludedVolumeModel.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <chrono>
#include <iomanip>
namespace
{
    constexpr double PI = 3.14159265358979323846;

    /*
     * Associated Legendre polynomial P_l^m(x)
     *
     * Uses the standard Condon-Shortley convention,
     * including the (-1)^m factor.
     */
    double associated_legendre(
        int l,
        int m,
        double x)
    {
        if (m < 0 || m > l)
            return 0.0;

        // P_m^m(x)
        double pmm = 1.0;

        if (m > 0)
        {
            const double somx2 =
                std::sqrt(
                    std::max(
                        0.0,
                        (1.0 - x) * (1.0 + x)
                    )
                );

            double fact = 1.0;

            for (int i = 1; i <= m; ++i)
            {
                pmm *= -fact * somx2;
                fact += 2.0;
            }
        }

        if (l == m)
            return pmm;

        // P_{m+1}^m(x)
        double pmmp1 =
            x * (2.0 * m + 1.0) * pmm;

        if (l == m + 1)
            return pmmp1;

        /*
         * Recurrence:
         *
         * P_l^m(x) =
         * [(2l-1)x P_{l-1}^m
         *  - (l+m-1)P_{l-2}^m] / (l-m)
         */
        double pll = 0.0;

        double pprev = pmm;
        double pcurr = pmmp1;

        for (int ll = m + 2; ll <= l; ++ll)
        {
            pll =
                (
                    (2.0 * ll - 1.0) * x * pcurr
                    - (ll + m - 1.0) * pprev
                )
                / (ll - m);

            pprev = pcurr;
            pcurr = pll;
        }

        return pcurr;
    }


    /*
     * Spherical harmonic Y_l^m(theta, phi)
     *
     * For m >= 0:
     *
     * Y_l^m =
     * sqrt[(2l+1)/(4pi) * (l-m)!/(l+m)!]
     * P_l^m(cos(theta)) exp(i m phi)
     *
     * For m < 0:
     *
     * Y_l^{-m} = (-1)^|m| conj(Y_l^|m|)
     */
    std::complex<double> spherical_harmonic(
        int l,
        int m,
        double theta,
        double phi)
    {
        if (std::abs(m) > l)
            return {0.0, 0.0};

        const double cosTheta =
            std::cos(theta);

        if (m >= 0)
        {
            const double P =
                associated_legendre(
                    l,
                    m,
                    cosTheta
                );

            /*
             * Calculate factorial ratio in logarithmic
             * form to avoid unnecessarily large factorials.
             */
            const double logNorm =
                0.5 *
                (
                    std::log(
                        (2.0 * l + 1.0) /
                        (4.0 * PI)
                    )
                    +
                    std::lgamma(l - m + 1.0)
                    -
                    std::lgamma(l + m + 1.0)
                );

            const double norm =
                std::exp(logNorm);

            const double phase =
                static_cast<double>(m) * phi;

            return
                norm *
                P *
                std::complex<double>(
                    std::cos(phase),
                    std::sin(phase)
                );
        }

        /*
         * Negative m:
         *
         * Y_l^{-m} = (-1)^|m| conj(Y_l^|m|)
         */
        const int mp = -m;

        const auto positive =
            spherical_harmonic(
                l,
                mp,
                theta,
                phi
            );

        const double sign =
            (mp % 2 == 0) ? 1.0 : -1.0;

        return sign * std::conj(positive);
    }


    
    /*
     * Spherical Bessel function j_l(x).
     *
     * Uses a small-x power series and downward recurrence,
     * matching the atomic multipole implementation.
     */
    double spherical_bessel_j(
        int l,
        double x)
    {
        if (l < 0)
            return 0.0;

        const double ax = std::abs(x);

        if (ax < 1.0e-12)
        {
            return l == 0 ? 1.0 : 0.0;
        }

        // Small-x power series.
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

        // Stable downward recurrence.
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

        const double j0 = std::sin(x) / x;

        return jl * (j0 / j0down);
    }


} // anonymous namespace


/*
 * Convert (l,m) into a flat coefficient index.
 *
 * Number of coefficients up to L:
 *
 *     (L+1)^2
 */
int ExcludedVolumeModel::lm_index(
    int l,
    int m)
{
    return l * l + l + m;
}


/*
 * Reference Gaussian dummy-atom form factor:
 *
 *     g_i(q) =
 *         V_i exp[-V_i^(2/3) q^2 / (4 pi)]
 *
 * V_i is in Angstrom^3.
 * q is in Angstrom^-1.
 */

double ExcludedVolumeModel::dummy_form_factor(
    double q,
    double volume)
{
    if (volume <= 0.0)
        return 0.0;

    return volume * std::exp(
        -std::pow(volume, 2.0 / 3.0) * q * q
        / (4.0 * PI)
    );
}


ExcludedVolumeGPUInputs ExcludedVolumeModel::prepare_gpu_inputs(
    const std::vector<AtomData>& atoms,
    const FormFactorTable& table,
    int L,
    double radiusAdjustmentFraction) const
{
    if (L < 0 || L > 64)
    {
        throw std::runtime_error(
            "ExcludedVolumeModel: GPU L must be between 0 and 64"
        );
    }

    ExcludedVolumeGPUInputs output;
    output.L = L;

    const double G =
        1.0 + 3.0 * radiusAdjustmentFraction;

    // Calculate the same arithmetic-mean centre as the CPU model
    // and atomic GPU preparation.
    double centreX = 0.0;
    double centreY = 0.0;
    double centreZ = 0.0;

    for (const auto& atom : atoms)
    {
        centreX += static_cast<double>(atom.x);
        centreY += static_cast<double>(atom.y);
        centreZ += static_cast<double>(atom.z);
    }

    if (!atoms.empty())
    {
        const double invN =
            1.0 / static_cast<double>(atoms.size());

        centreX *= invN;
        centreY *= invN;
        centreZ *= invN;
    }

    output.radialDistances.reserve(atoms.size());
    output.volumes.reserve(atoms.size());
    output.volumeCoefficients.reserve(atoms.size());
    output.atomIndices.reserve(atoms.size());

    for (std::size_t atomIndex = 0;
         atomIndex < atoms.size();
         ++atomIndex)
    {
        const auto& atom = atoms[atomIndex];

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
            std::cerr
                << "ExcludedVolumeModel: no parameters for atom "
                << atom.atomName
                << " in residue "
                << atom.residueName
                << "\n";

            continue;
        }

        const double volume =
            ff->excl_volume * G;

        if (volume <= 0.0)
            continue;

        const double x =
            static_cast<double>(atom.x) - centreX;

        const double y =
            static_cast<double>(atom.y) - centreY;

        const double z =
            static_cast<double>(atom.z) - centreZ;

        const double r =
            std::sqrt(x * x + y * y + z * z);

        output.radialDistances.push_back(
            static_cast<float>(r)
        );

        output.volumes.push_back(
            static_cast<float>(volume)
        );

        output.volumeCoefficients.push_back(
            static_cast<float>(
                std::pow(volume, 2.0 / 3.0) /
                (4.0 * PI)
            )
        );

        // Preserve the mapping to the original atomic GPU arrays.
        output.atomIndices.push_back(
            static_cast<std::uint32_t>(atomIndex)
        );
    }

    output.atomCount =
        static_cast<int>(output.atomIndices.size());

    std::cout
        << "[ExcludedVolumeGPU] Prepared inputs:\n"
        << "  Atoms: " << output.atomCount << "\n"
        << "  L: " << L << "\n"
        << "  Original atom indices: "
        << output.atomIndices.size() << "\n";

    return output;
}


/*
 * Calculate excluded-volume multipole coefficients C_lm(q).
 */
void ExcludedVolumeModel::compute_coefficients(
    const std::vector<AtomData>& atoms,
    const FormFactorTable& table,
    const std::vector<double>& qGrid,
    int L,
    double radiusAdjustmentFraction)
{
    using Clock = std::chrono::steady_clock;

    auto reportTiming = [](const char* name, Clock::time_point start)
    {
        const double elapsed =
            std::chrono::duration<double, std::milli>(
                Clock::now() - start
            ).count();

        std::cout
            << "[ExcludedVolume Timing] "
            << name << ": "
            << elapsed << " ms\n";
    };

    const auto functionStart = Clock::now();

    std::cout << ">>> ENTERED compute_coefficients <<<\n";

    if (L < 0)
        throw std::runtime_error(
            "ExcludedVolumeModel: L must be >= 0"
        );

    L_ = L;

    const int nCoefficients =
        (L_ + 1) * (L_ + 1);

    const double G =
        1.0 + 3.0 * radiusAdjustmentFraction;

    // Calculate all spherical Bessel orders into an existing buffer.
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

    // Calculate the arithmetic-mean molecular centre.
    double centreX = 0.0;
    double centreY = 0.0;
    double centreZ = 0.0;

    for (const auto& atom : atoms)
    {
        centreX += static_cast<double>(atom.x);
        centreY += static_cast<double>(atom.y);
        centreZ += static_cast<double>(atom.z);
    }

    if (!atoms.empty())
    {
        const double invN =
            1.0 / static_cast<double>(atoms.size());

        centreX *= invN;
        centreY *= invN;
        centreZ *= invN;
    }

    std::cout
        << "ExcludedVolumeModel coordinate centre: ("
        << centreX << ", "
        << centreY << ", "
        << centreZ << ") A\n";

    const auto atomPreprocessingStart = Clock::now();
    // Precompute atom-specific data.
    struct AtomExcludedVolumeData
    {
        double r = 0.0;
        double volume = 0.0;
        double volumeToTwoThirds = 0.0;

        std::vector<std::complex<double>> harmonics;
    };

    std::vector<AtomExcludedVolumeData> atomData;
    atomData.reserve(atoms.size());

    for (const auto& atom : atoms)
    {
        const FormFactor* ff = nullptr;

        if (!atom.atomType.empty() &&
            table.contains_atom_type(atom.atomType))
        {
            ff = &table.get_atom_type(atom.atomType);

            static int debugAtomTypeCount = 0;

            if (debugAtomTypeCount < 10)
            {
                std::cout
                    << "Using PEPSI atom type ["
                    << atom.atomType
                    << "] excl_volume = "
                    << ff->excl_volume
                    << "\n";

                ++debugAtomTypeCount;
            }
        }
        else if (table.contains_element(atom.element))
        {
            ff = &table.get_element(atom.element);

            static int debugElementCount = 0;

            if (debugElementCount < 10)
            {
                std::cout
                    << "Using elemental fallback for "
                    << atom.atomName
                    << " (element "
                    << atom.element
                    << ") excl_volume = "
                    << ff->excl_volume
                    << "\n";

                ++debugElementCount;
            }
        }
        else
        {
            std::cerr
                << "ExcludedVolumeModel: "
                << "no parameters for atom "
                << atom.atomName
                << " in residue "
                << atom.residueName
                << "\n";

            continue;
        }

        const double volume =
            ff->excl_volume * G;

        if (volume <= 0.0)
            continue;

        // Centred Cartesian coordinates.
        const double x =
            static_cast<double>(atom.x) - centreX;

        const double y =
            static_cast<double>(atom.y) - centreY;

        const double z =
            static_cast<double>(atom.z) - centreZ;

        const double r =
            std::sqrt(x * x + y * y + z * z);

        // Spherical coordinates.
        double theta = 0.0;
        double phi = 0.0;

        if (r > 1e-12)
        {
            const double cosTheta =
                std::clamp(z / r, -1.0, 1.0);

            theta = std::acos(cosTheta);
            phi = std::atan2(y, x);
        }

        // Precompute only non-negative m spherical harmonics.
        AtomExcludedVolumeData data;

        data.r = r;
        data.volume = volume;
        data.volumeToTwoThirds = std::pow(volume, 2.0 / 3.0);

        data.harmonics.resize(
            nCoefficients,
            std::complex<double>(0.0, 0.0)
        );

        for (int l = 0; l <= L_; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                const int index = lm_index(l, m);

                data.harmonics[index] =
                    spherical_harmonic(l, m, theta, phi);
            }
        }

        atomData.push_back(std::move(data));

    }

    reportTiming(
                "Atom preprocessing and spherical harmonics",
                atomPreprocessingStart
            );

    const auto allocationStart = Clock::now();
    // Allocate coefficients_[qIndex][lmIndex].
    coefficients_.clear();

    coefficients_.resize(
        qGrid.size(),
        std::vector<std::complex<double>>(
            nCoefficients,
            std::complex<double>(0.0, 0.0)
        )
    );
    reportTiming("Coefficient allocation", allocationStart);

    // Precompute i^l phase factors.
    std::vector<std::complex<double>> phases(L_ + 1);

    for (int l = 0; l <= L_; ++l)
    {
        switch (l % 4)
        {
            case 0: phases[l] = {1.0, 0.0}; break;
            case 1: phases[l] = {0.0, 1.0}; break;
            case 2: phases[l] = {-1.0, 0.0}; break;
            case 3: phases[l] = {0.0, -1.0}; break;
        }
    }

    // Allocate the Bessel buffer once.
    std::vector<double> bessel(L_ + 1, 0.0);

    // Main calculation.
    const auto mainCalculationStart = Clock::now();
    for (size_t iq = 0; iq < qGrid.size(); ++iq)
    {
        const double q = qGrid[iq];

        auto& coefficients = coefficients_[iq];

        for (const auto& atom : atomData)
        {
            const double g =
                atom.volume * std::exp(
                    -atom.volumeToTwoThirds * q * q
                    / (4.0 * PI)
                );

            sphericalBesselAll(
                L_,
                q * atom.r,
                bessel
            );

            for (int l = 0; l <= L_; ++l)
            {
                const double jl = bessel[l];

                const std::complex<double>& phase =
                    phases[l];

                const std::complex<double> prefactor =
                    4.0 * PI * phase * g * jl;

                // Accumulate only m >= 0.
                for (int m = 0; m <= l; ++m)
                {
                    const int index = lm_index(l, m);

                    const std::complex<double>& Y =
                        atom.harmonics[index];

                    coefficients[index] +=
                        prefactor * std::conj(Y);
                }
            }
        }

        // Reconstruct negative-m coefficients.
        for (int l = 0; l <= L_; ++l)
        {
            for (int m = 1; m <= l; ++m)
            {
                const int positiveIndex = lm_index(l, m);
                const int negativeIndex = lm_index(l, -m);

                const double sign =
                    ((l + m) % 2 == 0) ? 1.0 : -1.0;

                coefficients[negativeIndex] =
                    sign * std::conj(coefficients[positiveIndex]);
            }
        }
        
    }
    reportTiming(
        "Main q/atom/Bessel/coefficient calculation",
        mainCalculationStart
    );
    // Summary.
    std::cout
        << "ExcludedVolumeModel:\n"
        << "  Atoms: "
        << atomData.size()
        << "\n"
        << "  q points: "
        << qGrid.size()
        << "\n"
        << "  L: "
        << L_
        << "\n"
        << "  coefficients per q: "
        << nCoefficients
        << "\n";

    // Diagnostic: q = 0 excluded-volume normalisation.
    constexpr double Q_ZERO_TOLERANCE = 1.0e-12;

    size_t qZeroIndex = qGrid.size();

    for (size_t iq = 0; iq < qGrid.size(); ++iq)
    {
        if (std::abs(qGrid[iq]) <= Q_ZERO_TOLERANCE)
        {
            qZeroIndex = iq;
            break;
        }
    }

    if (qZeroIndex < qGrid.size())
    {
        double totalVolume = 0.0;

        for (const auto& atom : atomData)
            totalVolume += atom.volume;

        const double expectedC00 =
            std::sqrt(4.0 * PI) * totalVolume;

        const auto actualC00 =
            coefficients_[qZeroIndex][lm_index(0, 0)];

        const double error =
            std::abs(actualC00.real() - expectedC00);

        const double relativeError =
            expectedC00 > 1.0e-12
                ? error / expectedC00
                : 0.0;

        std::cout
            << "\nExcluded-volume q=0 normalisation check:\n"
            << "  q used: "
            << qGrid[qZeroIndex] << " A^-1\n"
            << "  Total excluded volume: "
            << totalVolume << " A^3\n"
            << "  Expected C_00: "
            << expectedC00 << "\n"
            << "  Actual C_00:   "
            << actualC00 << "\n"
            << "  Absolute error: "
            << error << "\n"
            << "  Relative error: "
            << relativeError << "\n";
    }
    else
    {
        std::cout
            << "\nExcluded-volume q=0 normalisation check skipped: "
            << "the supplied q grid does not contain q=0.\n";
    }
    reportTiming("Total compute_coefficients", functionStart);
}



/*
 * Access calculated coefficients.
 */
const std::vector<
    std::vector<std::complex<double>>
>&
ExcludedVolumeModel::coefficients() const
{
    return coefficients_;
}


void ExcludedVolumeModel::set_coefficients_from_positive(
    const std::vector<float>& positiveCoefficients,
    std::size_t qCount,
    int L
)
{
    if (L < 0)
        throw std::runtime_error("Multipole L cannot be negative");

    const std::size_t positiveCount =
        static_cast<std::size_t>((L + 1) * (L + 2) / 2);

    const std::size_t fullCount =
        static_cast<std::size_t>((L + 1) * (L + 1));

    const std::size_t expectedSize =
        qCount * positiveCount * 2;

    if (positiveCoefficients.size() != expectedSize)
    {
        throw std::runtime_error(
            "Incorrect positive-m excluded-volume coefficient buffer size"
        );
    }
    // Compare against the CPU coefficients before replacing them.
    const bool cpuCoefficientsAvailable =
        coefficients_.size() == qCount &&
        std::all_of(
            coefficients_.begin(),
            coefficients_.end(),
            [fullCount](const auto& row)
            {
                return row.size() == fullCount;
            }
        );

    if (cpuCoefficientsAvailable)
    {
        double maxCpuAbs = 0.0;

        // First pass: establish a scale for the relative-error threshold.
        for (std::size_t iq = 0; iq < qCount; ++iq)
        {
            for (int l = 0; l <= L; ++l)
            {
                for (int m = 0; m <= l; ++m)
                {
                    const std::size_t triangularIndex =
                        static_cast<std::size_t>(l * (l + 1) / 2 + m);

                    const std::size_t inputIndex =
                        (iq * positiveCount + triangularIndex) * 2;

                    const std::size_t fullIndex =
                        static_cast<std::size_t>(l * l + l + m);

                    maxCpuAbs = std::max(
                        maxCpuAbs,
                        std::abs(coefficients_[iq][fullIndex])
                    );
                }
            }
        }

        const double relativeThreshold = maxCpuAbs * 1.0e-6;

        double maxAbsoluteError = 0.0;
        double maxRelativeError = 0.0;
        long double sumSquaredDifference = 0.0L;
        long double sumSquaredCpu = 0.0L;

        std::size_t maxErrorQ = 0;
        int maxErrorL = 0;
        int maxErrorM = 0;

        std::size_t relativeErrorCount = 0;
        std::size_t maxRelativeErrorQ = 0;
        int maxRelativeErrorL = 0;
        int maxRelativeErrorM = 0;

        std::complex<double> maxAbsoluteErrorCpu{0.0, 0.0};
        std::complex<double> maxAbsoluteErrorGpu{0.0, 0.0};

        std::complex<double> maxRelativeErrorCpu{0.0, 0.0};
        std::complex<double> maxRelativeErrorGpu{0.0, 0.0};
        for (std::size_t iq = 0; iq < qCount; ++iq)
        {
            for (int l = 0; l <= L; ++l)
            {
                for (int m = 0; m <= l; ++m)
                {
                    const std::size_t triangularIndex =
                        static_cast<std::size_t>(l * (l + 1) / 2 + m);

                    const std::size_t inputIndex =
                        (iq * positiveCount + triangularIndex) * 2;

                    const std::size_t fullIndex =
                        static_cast<std::size_t>(l * l + l + m);

                    const std::complex<double>& cpu =
                        coefficients_[iq][fullIndex];

                    const std::complex<double> gpu(
                        positiveCoefficients[inputIndex],
                        positiveCoefficients[inputIndex + 1]
                    );

                    const double absoluteError = std::abs(gpu - cpu);

                    sumSquaredDifference +=
                        static_cast<long double>(absoluteError) *
                        absoluteError;

                    sumSquaredCpu +=
                        static_cast<long double>(std::norm(cpu));

                    if (absoluteError > maxAbsoluteError)
                    {
                        maxAbsoluteError = absoluteError;
                        maxErrorQ = iq;
                        maxErrorL = l;
                        maxErrorM = m;

                        maxAbsoluteErrorCpu = cpu;
                        maxAbsoluteErrorGpu = gpu;
                    }

                    // Avoid misleading relative errors for coefficients
                    // that are effectively zero.
                    if (std::abs(cpu) > relativeThreshold)
                    {
                        const double relativeError =
                            absoluteError / std::abs(cpu);

                        if (relativeError > maxRelativeError)
                        {
                            maxRelativeError = relativeError;

                            maxRelativeErrorQ = iq;
                            maxRelativeErrorL = l;
                            maxRelativeErrorM = m;

                            maxRelativeErrorCpu = cpu;
                            maxRelativeErrorGpu = gpu;
                        }

                        ++relativeErrorCount;
                    }
                }
            }
        }

        const double relativeRmsError =
            sumSquaredCpu > 0.0L
                ? std::sqrt(
                    static_cast<double>(
                        sumSquaredDifference / sumSquaredCpu
                    )
                  )
                : 0.0;
        std::ios oldFormat(nullptr);
        oldFormat.copyfmt(std::cout);
        std::cout << std::scientific << std::setprecision(10);

        std::cout << "\n===== EXCLUDED-VOLUME CPU/GPU COMPARISON =====\n";

        std::cout << "Compared positive-m coefficients: "
                << qCount * positiveCount << "\n";

        std::cout << "Maximum CPU coefficient magnitude: "
                << maxCpuAbs << "\n";

        std::cout << "Relative-error threshold: "
                << relativeThreshold << "\n";

        std::cout << "\n--- Global errors ---\n";

        std::cout << "Maximum absolute error: "
                << maxAbsoluteError << "\n";

        std::cout << "Maximum absolute error / maximum CPU magnitude: "
                << (maxCpuAbs > 0.0
                        ? maxAbsoluteError / maxCpuAbs
                        : 0.0)
                << "\n";

        std::cout << "Maximum relative error: "
                << maxRelativeError << "\n";

        std::cout << "Relative RMS error: "
                << relativeRmsError << "\n";

        std::cout << "Relative-error values included: "
                << relativeErrorCount << "\n";

        std::cout << "\n--- Maximum absolute error coefficient ---\n";

        std::cout << "Location: q index " << maxErrorQ
                << ", l=" << maxErrorL
                << ", m=" << maxErrorM << "\n";

        std::cout << "CPU: " << maxAbsoluteErrorCpu << "\n";
        std::cout << "GPU: " << maxAbsoluteErrorGpu << "\n";

        std::cout << "CPU magnitude: "
                << std::abs(maxAbsoluteErrorCpu) << "\n";

        std::cout << "Absolute error: "
                << maxAbsoluteError << "\n";

        std::cout << "\n--- Maximum relative error coefficient ---\n";

        std::cout << "Location: q index " << maxRelativeErrorQ
                << ", l=" << maxRelativeErrorL
                << ", m=" << maxRelativeErrorM << "\n";

        std::cout << "CPU: " << maxRelativeErrorCpu << "\n";
        std::cout << "GPU: " << maxRelativeErrorGpu << "\n";

        std::cout << "CPU magnitude: "
                << std::abs(maxRelativeErrorCpu) << "\n";

        std::cout << "Absolute error: "
                << std::abs(maxRelativeErrorGpu - maxRelativeErrorCpu) << "\n";

        std::cout << "Relative error: "
                << maxRelativeError << "\n";

        if (qCount > 0)
        {
            const std::complex<double> cpuC00 = coefficients_[0][0];

            const std::complex<double> gpuC00(
                positiveCoefficients[0],
                positiveCoefficients[1]
            );
            
        std::cout << "\n--- Local high-order coefficient inspection ---\n";

        const std::size_t diagnosticQ = 1113;

        if (diagnosticQ < qCount)
        {
            for (int l = 0; l <= L; ++l)
            {
                const int m = 12;

                if (m > l)
                    continue;

                const std::size_t triangularIndex =
                    static_cast<std::size_t>(l * (l + 1) / 2 + m);

                const std::size_t inputIndex =
                    (diagnosticQ * positiveCount + triangularIndex) * 2;

                const std::size_t fullIndex =
                    static_cast<std::size_t>(l * l + l + m);

                const std::complex<double> cpu =
                    coefficients_[diagnosticQ][fullIndex];

                const std::complex<double> gpu(
                    positiveCoefficients[inputIndex],
                    positiveCoefficients[inputIndex + 1]
                );

                const double absoluteError = std::abs(gpu - cpu);

                const double relativeError =
                    std::abs(cpu) > 0.0
                        ? absoluteError / std::abs(cpu)
                        : 0.0;

                std::cout
                    << "l=" << l
                    << " m=" << m
                    << " CPU=" << cpu
                    << " GPU=" << gpu
                    << " absError=" << absoluteError
                    << " relError=" << relativeError
                    << "\n";
            }
        }

        std::cout << "-----------------------------------------------\n";
            std::cout << "\n--- First q-point C00 ---\n";
            std::cout << "CPU: " << cpuC00 << "\n";
            std::cout << "GPU: " << gpuC00 << "\n";
            std::cout << "Absolute difference: "
                    << std::abs(gpuC00 - cpuC00) << "\n";
        }

        std::cout << "==============================================\n\n";

        std::cout.copyfmt(std::ios(nullptr));
    }
    else
    {
        std::cout
            << "[ExcludedVolumeGPU] CPU/GPU comparison skipped: "
            << "CPU coefficients are not available at the time of transfer.\n";
    }

    coefficients_.assign(
        qCount,
        std::vector<std::complex<double>>(fullCount, {0.0, 0.0})
    );

    for (std::size_t iq = 0; iq < qCount; ++iq)
    {
        for (int l = 0; l <= L; ++l)
        {
            for (int m = 0; m <= l; ++m)
            {
                const std::size_t triangularIndex =
                    static_cast<std::size_t>(l * (l + 1) / 2 + m);

                const std::size_t inputIndex =
                    (iq * positiveCount + triangularIndex) * 2;

                const std::complex<double> positive(
                    positiveCoefficients[inputIndex],
                    positiveCoefficients[inputIndex + 1]
                );

                const std::size_t positiveFullIndex =
                    static_cast<std::size_t>(l * l + l + m);

                coefficients_[iq][positiveFullIndex] = positive;

                if (m > 0)
                {
                    const std::size_t negativeFullIndex =
                        static_cast<std::size_t>(l * l + l - m);

                    const double sign =
                        ((l + m) % 2 == 0) ? 1.0 : -1.0;

                    coefficients_[iq][negativeFullIndex] =
                        sign * std::conj(positive);
                }
            }
        }
    }
}