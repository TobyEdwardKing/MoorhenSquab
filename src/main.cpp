
#include <emscripten/bind.h>
#include <emscripten/emscripten.h>
#include "atomExtractor.hpp"
#include "formFactor.hpp"
#include "ApplicationState.hpp"
#include "DebyeCalculator.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include "proteinAtomType.hpp"
#include "excludedVolumeModel.hpp"
#include "scatteringModel.hpp"
#include "hydrationShell.hpp"
#include <chrono>
#include <iomanip>
#include <cstdint>

ApplicationState app;
DebyeCalculator calculator;
ProteinAtomTypeTable proteinAtomTypes;
ScatteringModel scatteringModel;
ExcludedVolumeModel excludedVolumeModel;
ExcludedVolumeGPUInputs excludedVolumeGpuInputs;
HydrationShell hydrationShell;
std::vector<HydrationPoint> hydrationPoints;
struct HydrationCombinedTerms
{
    double atomicPower = 0.0;
    double excludedPower = 0.0;
    double hydrationPower = 0.0;

    double atomicExcludedCross = 0.0;
    double atomicHydrationCross = 0.0;
    double excludedHydrationCross = 0.0;
};

std::vector<HydrationCombinedTerms> hydrationCombinedTerms;
double preparedSolventDensity = 0.0;
bool hydrationCombinedTermsPrepared = false;
std::vector<float> hydrationCombinedIntensityBuffer;

void prepare_hydration_combined_multipole_terms(double solventDensity)
{
    using Clock = std::chrono::steady_clock;
    const auto totalStart = Clock::now();

    auto reportStage = [](const char* stage, Clock::time_point start)
    {
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(
                Clock::now() - start
            ).count();

        std::cout
            << "[Timing] " << stage << ": "
            << std::fixed << std::setprecision(2)
            << elapsedMs << " ms\n";
    };

    const auto inputStart = Clock::now();

    if (!std::isfinite(solventDensity))
        throw std::runtime_error("Solvent density must be finite");

    const auto& atomic = scatteringModel.multipoles();
    const auto& excluded = excludedVolumeModel.coefficients();
    const auto& hydration = hydrationShell.coefficients();
    reportStage("Hydration terms: input access", inputStart);

    if (atomic.empty() ||
        excluded.size() != atomic.size() ||
        hydration.size() != atomic.size())
    {
        throw std::runtime_error(
            "Atomic, excluded-volume and hydration q-grid sizes do not match"
        );
    }

    const auto calculationStart = Clock::now();

    constexpr double WATER_FORM_FACTOR_AT_ZERO = 10.0;

    hydrationCombinedTerms.clear();
    hydrationCombinedTerms.reserve(atomic.size());

    for (std::size_t qIndex = 0; qIndex < atomic.size(); ++qIndex)
    {
        const auto& atomicRow = atomic[qIndex];
        const auto& excludedRow = excluded[qIndex];
        const auto& hydrationRow = hydration[qIndex];

        if (atomicRow.size() != excludedRow.size() ||
            atomicRow.size() != hydrationRow.size())
        {
            throw std::runtime_error(
                "Atomic, excluded-volume and hydration multipole counts do not match"
            );
        }

        const double waterShape =
            hydrationShell.water_form_factor(qIndex) /
            WATER_FORM_FACTOR_AT_ZERO;

        HydrationCombinedTerms terms;

        for (std::size_t lm = 0; lm < atomicRow.size(); ++lm)
        {
            const std::complex<double> A = atomicRow[lm];
            const std::complex<double> C = excludedRow[lm];
            const std::complex<double> B = waterShape * hydrationRow[lm];

            terms.atomicPower += std::norm(A);
            terms.excludedPower += std::norm(C);
            terms.hydrationPower += std::norm(B);

            terms.atomicExcludedCross += std::real(A * std::conj(C));
            terms.atomicHydrationCross += std::real(A * std::conj(B));
            terms.excludedHydrationCross += std::real(C * std::conj(B));
        }

        hydrationCombinedTerms.push_back(terms);
    }
    reportStage("Hydration terms: q/multipole calculation", calculationStart);
    preparedSolventDensity = solventDensity;
    hydrationCombinedTermsPrepared = true;
    reportStage("Hydration terms: total preparation", totalStart);
}

std::vector<float> get_combined_multipole_intensities(
    double solventDensity
)
{
    const auto& atomic = scatteringModel.multipoles();
    const auto& excluded = excludedVolumeModel.coefficients();

    if (atomic.empty()) {
        throw std::runtime_error(
            "Atomic multipoles have not been calculated"
        );
    }

    if (excluded.empty()) {
        throw std::runtime_error(
            "Excluded-volume multipoles have not been calculated"
        );
    }

    if (atomic.size() != excluded.size()) {
        throw std::runtime_error(
            "Atomic and excluded-volume q-grid sizes do not match"
        );
    }

    std::vector<float> intensities;
    intensities.reserve(atomic.size());

    constexpr double FOUR_PI = 4.0 * 3.14159265358979323846;

    for (std::size_t qIndex = 0; qIndex < atomic.size(); ++qIndex) {
        const auto& atomicRow = atomic[qIndex];
        const auto& excludedRow = excluded[qIndex];

        if (atomicRow.size() != excludedRow.size()) {
            throw std::runtime_error(
                "Atomic and excluded-volume multipole counts do not match"
            );
        }

        double intensity = 0.0;

        for (std::size_t lm = 0; lm < atomicRow.size(); ++lm) {
            const std::complex<double> total =
                atomicRow[lm] - solventDensity * excludedRow[lm];

            intensity += std::norm(total);
        }

        intensity /= FOUR_PI;
        intensities.push_back(static_cast<float>(intensity));
    }

    return intensities;
}


void calculate_hydration_combined_multipole_intensities(
    double solventDensity,
    double shellContrast,
    double radiusAdjustmentFraction
)
{
    if (!std::isfinite(radiusAdjustmentFraction) ||
        radiusAdjustmentFraction < -0.05 ||
        radiusAdjustmentFraction > 0.05)
    {
        throw std::runtime_error(
            "Radius adjustment fraction must be between -0.05 and 0.05"
        );
    }

    if (!std::isfinite(solventDensity) ||
        !std::isfinite(shellContrast))
    {
        throw std::runtime_error(
            "Solvent density and shell contrast must be finite"
        );
    }

    if (!hydrationCombinedTermsPrepared ||
        solventDensity != preparedSolventDensity)
    {
        throw std::runtime_error(
            "Hydration combined terms have not been prepared for this solvent density"
        );
    }

    constexpr double FOUR_PI = 4.0 * 3.14159265358979323846;

    const double G = 1.0 + 3.0 * radiusAdjustmentFraction;
    const double rho = solventDensity;
    const double shell = shellContrast;

    // Resize the existing buffer rather than allocating a new vector.
    hydrationCombinedIntensityBuffer.resize(
        hydrationCombinedTerms.size()
    );

    for (size_t i = 0; i < hydrationCombinedTerms.size(); ++i)
    {
        const auto& terms = hydrationCombinedTerms[i];

        const double intensity =
            terms.atomicPower
            + rho * rho * G * G * terms.excludedPower
            + shell * shell * terms.hydrationPower
            - 2.0 * rho * G * terms.atomicExcludedCross
            + 2.0 * shell * terms.atomicHydrationCross
            - 2.0 * rho * G * shell * terms.excludedHydrationCross;

        hydrationCombinedIntensityBuffer[i] =
            static_cast<float>(intensity / FOUR_PI);
    }
}

std::vector<float> get_hydration_combined_multipole_intensities(
    double solventDensity,
    double shellContrast,
    double radiusAdjustmentFraction
)
{
    calculate_hydration_combined_multipole_intensities(
        solventDensity,
        shellContrast,
        radiusAdjustmentFraction
    );

    return hydrationCombinedIntensityBuffer;
}
emscripten::val get_hydration_combined_multipole_intensities_view(
    double solventDensity,
    double shellContrast,
    double radiusAdjustmentFraction
)
{
    calculate_hydration_combined_multipole_intensities(
        solventDensity,
        shellContrast,
        radiusAdjustmentFraction
    );

    return emscripten::val(
        emscripten::typed_memory_view(
            hydrationCombinedIntensityBuffer.size(),
            hydrationCombinedIntensityBuffer.data()
        )
    );
}

static int selectedMultipoleL = 0;
int get_multipole_L()
{
    return selectedMultipoleL;
}


void prepare_debye_gpu(
    const std::string& elementJson,
    const std::string& saxsAtomTypeJson,
    const std::string& residueAtomTypeJson,
    const std::string& contents,
    const std::string& filename,
    const std::vector<float>& qValues,
    bool debug)
{
    using Clock = std::chrono::steady_clock;

    auto reportStage = [](const char* stage, Clock::time_point start)
    {
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(
                Clock::now() - start
            ).count();

        std::cout
            << "[Timing] " << stage << ": "
            << std::fixed << std::setprecision(2)
            << elapsedMs << " ms\n";
    };
    
    if (debug){
        std::cout << "ENTERED prepare_debye_gpu\n";
        std::cout << "Debug diagnostics: "
                << (debug ? "enabled" : "disabled") << "\n";
    }

    FormFactorTable table;

    if (!table.load_element_table(elementJson))
    {
        throw std::runtime_error(
            "Failed loading element form factors");
    }

    if (!table.load_atomtype_table(saxsAtomTypeJson))
    {
        throw std::runtime_error(
            "Failed loading SAXS atom type form factors");
    }

    if (!proteinAtomTypes.load_from_string(residueAtomTypeJson))
    {
        throw std::runtime_error(
            "Failed loading residue atom types");
    }

    app.atoms =
        AtomExtractor::extract_atoms_from_string(
            contents,
            filename,
            proteinAtomTypes);

    /*
     * Convert q-grid to double precision.
     */
    std::vector<double> qGrid(
        qValues.begin(),
        qValues.end()
    );

    /*
     * Generate hydration-shell geometry before choosing L.
     */
    constexpr double HYDRATION_GRID_SPACING = 3.5;
    const auto hydrationGeometryStart = Clock::now();

    hydrationPoints = hydrationShell.generate(
        app.atoms,
        table,
        HYDRATION_GRID_SPACING
    );
    

    if (hydrationPoints.empty())
    {
        throw std::runtime_error(
            "Hydration-shell generation returned no points."
        );
    }

    const double hydrationVolume =
        HydrationShell::total_volume(hydrationPoints);

    const double hydrationRg =
        HydrationShell::radius_of_gyration(hydrationPoints);

    // Use the same arithmetic-mean atomic centre as the other
    // multipole calculations.
    double cx = 0.0;
    double cy = 0.0;
    double cz = 0.0;

    for (const auto& atom : app.atoms)
    {
        cx += atom.x;
        cy += atom.y;
        cz += atom.z;
    }

    if (app.atoms.empty())
    {
        throw std::runtime_error(
            "Cannot calculate hydration centre: no atoms were extracted."
        );
    }

    cx /= static_cast<double>(app.atoms.size());
    cy /= static_cast<double>(app.atoms.size());
    cz /= static_cast<double>(app.atoms.size());

    const std::vector<double> hydrationCentre = {cx, cy, cz};

    if (qGrid.empty() || qGrid.back() <= 0.0)
    {
        throw std::runtime_error(
            "Cannot select multipole order: invalid q-grid."
        );
    }

    // Estimate L from q_max * Rg of the generated hydration shell.
    const int MULTIPOLE_L = std::max(
        1,
        static_cast<int>(std::ceil(qGrid.back() * hydrationRg))
    );

    selectedMultipoleL = MULTIPOLE_L;
    reportStage("Hydration-shell setup", hydrationGeometryStart);    
    if (debug) {
        std::cout
            << "\n===== HYDRATION SHELL GEOMETRY =====\n"
            << "  Grid-cell width: "
            << hydrationShell.grid_spacing() << " A\n"
            << "  Shell thickness: "
            << hydrationShell.shell_thickness() << " A\n"
            << "  Shell points: " << hydrationPoints.size() << "\n"
            << "  Represented shell volume: "
            << hydrationVolume << " A^3\n"
            << "  Shell Rg: " << hydrationRg << " A\n"
            << "  q_max: " << qGrid.back() << " A^-1\n"
            << "  Selected L: " << MULTIPOLE_L << "\n"
            << "====================================\n";
    }
    /*
     * Atomic multipole calculation.
     */
    const auto atomicMultipolesStart = Clock::now();

    // Prepare coordinates and spherical harmonics for the GPU.
    scatteringModel.prepare_multipole_gpu_inputs(
        app.atoms,
        MULTIPOLE_L
    );

    // Retain the CPU calculation in debug mode as a reference.
    // The GPU result will replace these coefficients afterwards.
    if (debug)
    {
        scatteringModel.compute_multipoles(
            app.atoms,
            table,
            qGrid,
            MULTIPOLE_L
        );
    }

    // Prepare excluded-volume inputs for the GPU.
    const auto excludedVolumePreparationStart = Clock::now();

    excludedVolumeGpuInputs =
        excludedVolumeModel.prepare_gpu_inputs(
            app.atoms,
            table,
            MULTIPOLE_L
        );

    reportStage(
        "Excluded-volume GPU input preparation",
        excludedVolumePreparationStart
    );

    // Retain the CPU calculation only as a debug reference.
    if (debug)
    {
        const auto excludedVolumeCpuStart = Clock::now();

        excludedVolumeModel.compute_coefficients(
            app.atoms,
            table,
            qGrid,
            MULTIPOLE_L
        );

        reportStage(
            "Excluded-volume CPU reference",
            excludedVolumeCpuStart
        );
    }
    std::cout
        << "Atomic multipoles calculated:\n"
        << "  Atoms: " << app.atoms.size() << "\n"
        << "  q points: " << qGrid.size() << "\n"
        << "  L: " << MULTIPOLE_L << "\n"
        << "  coefficients per q: "
        << (MULTIPOLE_L + 1) * (MULTIPOLE_L + 1)
        << "\n";

    // /*
    //  * Validate excluded-volume multipoles.
    //  */
    // const int EXCLUDED_VOLUME_L = MULTIPOLE_L;

    // const auto& excludedVolumeCoefficients =
    //     excludedVolumeModel.coefficients();

    // if (excludedVolumeCoefficients.size() != qGrid.size()) {
    //     throw std::runtime_error(
    //         "Excluded-volume q-grid size does not match requested q-grid"
    //     );
    // }

    // const std::size_t expectedCoefficientCount =
    //     (MULTIPOLE_L + 1) * (MULTIPOLE_L + 1);

    // for (std::size_t i = 0; i < excludedVolumeCoefficients.size(); ++i) {
    //     if (excludedVolumeCoefficients[i].size() != expectedCoefficientCount) {
    //         throw std::runtime_error(
    //             "Incorrect excluded-volume coefficient count at q index " +
    //             std::to_string(i)
    //         );
    //     }
    // }

    // std::cout
    //     << "Excluded-volume multipoles calculated:\n"
    //     << "  Atoms: " << app.atoms.size() << "\n"
    //     << "  q points requested: " << qGrid.size() << "\n"
    //     << "  q rows stored: "
    //     << excludedVolumeCoefficients.size() << "\n"
    //     << "  L: " << EXCLUDED_VOLUME_L << "\n"
    //     << "  coefficients per q: "
    //     << (EXCLUDED_VOLUME_L + 1) * (EXCLUDED_VOLUME_L + 1)
    //     << "\n";

    /*
     * q=0 excluded-volume normalisation diagnostic.
     */
     if (debug)
    {
        const std::vector<double> testQ = {0.0};

        ExcludedVolumeModel excludedVolumeZeroModel;

        excludedVolumeZeroModel.compute_coefficients(
            app.atoms,
            table,
            testQ,
            MULTIPOLE_L
        );

        const auto& zeroCoefficients =
            excludedVolumeZeroModel.coefficients();

        if (!zeroCoefficients.empty() &&
            !zeroCoefficients.front().empty())
        {
            const auto& c00 = zeroCoefficients.front()[0];

            std::cout
                << "Excluded-volume q=0 normalisation check:\n"
                << "  C00: ("
                << c00.real() << ", "
                << c00.imag() << ")\n";
        }

        run_spherical_bessel_test();
    

        // Validate the 2L-sample interpolation against direct coefficient
        // calculations at 16 q-values spanning the experimental range.
        constexpr std::size_t VALIDATION_Q_COUNT = 16;

        std::vector<double> validationQ(VALIDATION_Q_COUNT);

        for (std::size_t i = 0; i < VALIDATION_Q_COUNT; ++i) {
            const double t =
                static_cast<double>(i) /
                static_cast<double>(VALIDATION_Q_COUNT - 1);

            validationQ[i] =
                qGrid.front() + t * (qGrid.back() - qGrid.front());
        }


        // Existing 2L-sample interpolation.
        const auto interpStart = Clock::now();

        hydrationShell.compute_multipoles(
            hydrationPoints,
            table,
            validationQ,
            hydrationCentre,
            MULTIPOLE_L,
            true);

        const auto interpolated = hydrationShell.coefficients();

        const std::vector<std::vector<std::complex<double>>>
            interpolatedCopy(interpolated);

        const double interpMs =
            std::chrono::duration<double, std::milli>(
                Clock::now() - interpStart).count();

        // Direct calculation at every validation q-value.
        const auto directStart = Clock::now();
        
        hydrationShell.compute_multipoles(
            hydrationPoints,
            table,
            validationQ,
            hydrationCentre,
            MULTIPOLE_L,
            false);

        const auto direct = hydrationShell.coefficients();

        const std::vector<std::vector<std::complex<double>>>
            directCopy(direct);

        const double directMs =
            std::chrono::duration<double, std::milli>(
                Clock::now() - directStart).count();

        // Compare all complex coefficients across all validation q-values.
        double maxAbsError = 0.0;
        double maxDirectMagnitude = 0.0;
        long double sumErrorSquared = 0.0L;
        long double sumDirectSquared = 0.0L;
        std::size_t compared = 0;

        for (std::size_t iq = 0; iq < validationQ.size(); ++iq) {
            for (std::size_t lm = 0;
                lm < directCopy[iq].size(); ++lm) {

                const double error = std::abs(
                    interpolatedCopy[iq][lm] - directCopy[iq][lm]);

                const double reference =
                    std::abs(directCopy[iq][lm]);

                maxAbsError = std::max(maxAbsError, error);
                maxDirectMagnitude =
                    std::max(maxDirectMagnitude, reference);

                sumErrorSquared +=
                    static_cast<long double>(error) * error;

                sumDirectSquared +=
                    static_cast<long double>(reference) * reference;

                ++compared;
            }
        }

        const double maxRelativeError =
            maxDirectMagnitude > 0.0
                ? maxAbsError / maxDirectMagnitude
                : maxAbsError;

        const double rmsRelativeError =
            sumDirectSquared > 0.0L
                ? std::sqrt(
                    static_cast<double>(
                        sumErrorSquared / sumDirectSquared))
                : std::sqrt(
                    static_cast<double>(
                        sumErrorSquared /
                        std::max<std::size_t>(compared, 1)));

        std::cout << std::fixed << std::setprecision(3)
                << "[Hydration validation] L=" << MULTIPOLE_L
                << ", q samples=" << VALIDATION_Q_COUNT
                << ", coefficients=" << compared << '\n'
                << "  Interpolated: " << interpMs << " ms\n"
                << "  Direct:       " << directMs << " ms\n"
                << std::scientific << std::setprecision(3)
                << "  Max error / max direct magnitude: "
                << maxRelativeError << '\n'
                << "  Relative RMS coefficient error:   "
                << rmsRelativeError << '\n';
        

        /*
        * Independent q=0 hydration normalisation check.
        *
        * This checks the volume-weighted geometric coefficients.
        * It does not validate the water form factor or the physical
        * hydration contrast.
        */
        const std::vector<double> hydrationZeroQ = {0.0};

        hydrationShell.compute_multipoles(
            hydrationPoints,
            table,
            hydrationZeroQ,
            hydrationCentre,
            0
        );

        const auto& hydrationZeroCoefficients =
            hydrationShell.coefficients();

        const double expectedB00 =
            std::sqrt(4.0 * 3.14159265358979323846) *
            hydrationVolume;

        const double actualB00 =
            hydrationZeroCoefficients.at(0).at(0).real();

        const double relativeError =
            std::abs(actualB00 - expectedB00) /
            std::max(std::abs(expectedB00), 1.0e-30);

        std::cout
            << "Hydration q=0 B00 check:\n"
            << "  Expected: " << expectedB00 << "\n"
            << "  Actual: " << actualB00 << "\n"
            << "  Relative error: " << relativeError << '\n';
    }
    /*
     * Calculate hydration-shell multipoles on the full q-grid.
     * This must follow the q=0 diagnostic because that diagnostic
     * overwrites the shell's stored coefficients.
     */
/*
 * Full-grid direct hydration calculation is retained only as a
 * debug reference. It is deliberately performed before the
 * production interpolation calculation, because both overwrite
 * hydrationShell.coefficients().
 */
    if (debug)
    {
        const auto hydrationDirectStart = Clock::now();

        hydrationShell.compute_multipoles(
            hydrationPoints,
            table,
            qGrid,
            hydrationCentre,
            MULTIPOLE_L,
            false
        );

        reportStage(
            "Full-grid direct hydration reference",
            hydrationDirectStart
        );
    }

    /*
    * Production hydration multipoles.
    * Interpolate across the requested q-grid using the existing
    * interpolation implementation.
    */
    const auto hydrationInterpolationStart = Clock::now();

    hydrationShell.compute_multipoles(
        hydrationPoints,
        table,
        qGrid,
        hydrationCentre,
        MULTIPOLE_L,
        true
    );

    reportStage(
        "Full-grid interpolated hydration multipoles",
        hydrationInterpolationStart
    );
        if (debug)
        {
            hydrationShell.validate_interpolation(
                hydrationPoints,
                qGrid,
                hydrationCentre,
                25
            );
        

            const double diagnosticSolventDensity = 0.334;

            const std::vector<double> diagnosticShellContrasts = {
                0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03
            };

            for (double contrast : diagnosticShellContrasts)
            {
                std::cout
                    << "\nValidating combined intensity interpolation"
                    << " for shell contrast = " << contrast << " e-/A^3\n";

                hydrationShell.validate_combined_intensity_interpolation(
                    hydrationPoints,
                    qGrid,
                    hydrationCentre,
                    scatteringModel.multipoles(),
                    excludedVolumeModel.coefficients(),
                    diagnosticSolventDensity,
                    contrast,
                    0.0, // radius adjustment fraction
                    25
                );
            }
        }

        const auto& fullHydrationCoefficients =
            hydrationShell.coefficients();

        if (fullHydrationCoefficients.size() != qGrid.size())
        {
            throw std::runtime_error(
                "Hydration-shell q-grid size does not match requested q-grid"
            );
        }

        const std::size_t expectedHydrationCoefficientCount =
            (MULTIPOLE_L + 1) * (MULTIPOLE_L + 1);

        for (std::size_t i = 0;
            i < fullHydrationCoefficients.size();
            ++i)
        {
            if (fullHydrationCoefficients[i].size() !=
                expectedHydrationCoefficientCount)
            {
                throw std::runtime_error(
                    "Incorrect hydration-shell coefficient count at q index " +
                    std::to_string(i)
                );
            }
        }

        std::cout
            << "Hydration-shell multipoles calculated:\n"
            << "  Shell points: " << hydrationPoints.size() << "\n"
            << "  q points: " << fullHydrationCoefficients.size() << "\n"
            << "  L: " << MULTIPOLE_L << "\n"
            << "  coefficients per q: "
            << expectedHydrationCoefficientCount << "\n";

    /*
    * Debye GPU buffers are only required for debug calculations.
    */
    // if (debug)
    // {
        const auto gpuBufferStart = Clock::now();

        calculator.prepare_amplitudes(app.atoms, table, qValues);

        if (debug) {
            calculator.prepare_positions(app.atoms);
        }

        reportStage("Debye GPU buffer preparation", gpuBufferStart);

        std::cout << "Debye positions = "
                << calculator.get_positions().size()
                << "\n";

        std::cout << "Debye amplitudes = "
                << calculator.get_amplitudes().size()
                << "\n";
}
// }


/*
 * Return a multipole intensity curve for a requested L.
 */
std::vector<float> get_multipole_intensities(
    int requestedL)
{
    const auto& multipoles =
        scatteringModel.multipoles();

    std::vector<float> intensities;

    intensities.reserve(
        multipoles.size()
    );

    for (size_t iq = 0;
         iq < multipoles.size();
         ++iq)
    {
        const double intensity =
            scatteringModel.intensity_from_multipoles(
                iq,
                requestedL
            );

        intensities.push_back(
            static_cast<float>(intensity)
        );
    }

    return intensities;
}


emscripten::val get_positions_view()
{
    const auto& data = calculator.get_positions();

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<float*>(data.data())
        )
    );
}

emscripten::val get_amplitudes_view()
{
    const auto& data = calculator.get_amplitudes();

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<float*>(data.data())
        )
    );
}

emscripten::val get_multipole_gpu_positions_view()
{
    const auto& data = scatteringModel.multipole_gpu_positions();

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<float*>(data.data())
        )
    );
}

emscripten::val get_multipole_gpu_harmonics_view()
{
    const auto& data = scatteringModel.multipole_gpu_harmonics();

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<float*>(data.data())
        )
    );
}
emscripten::val get_excluded_volume_gpu_radial_distances_view()
{
    const auto& data = excludedVolumeGpuInputs.radialDistances;

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<float*>(data.data())
        )
    );
}

emscripten::val get_excluded_volume_gpu_volumes_view()
{
    const auto& data = excludedVolumeGpuInputs.volumes;

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<float*>(data.data())
        )
    );
}

emscripten::val get_excluded_volume_gpu_volume_coefficients_view()
{
    const auto& data = excludedVolumeGpuInputs.volumeCoefficients;

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<float*>(data.data())
        )
    );
}

emscripten::val get_excluded_volume_gpu_atom_indices_view()
{
    const auto& data = excludedVolumeGpuInputs.atomIndices;

    return emscripten::val(
        emscripten::typed_memory_view(
            data.size(),
            const_cast<std::uint32_t*>(data.data())
        )
    );
}

// emscripten::val get_excluded_volume_gpu_harmonics_view()
// {
//     const auto& data = excludedVolumeGpuInputs.harmonics;

//     return emscripten::val(
//         emscripten::typed_memory_view(
//             data.size(),
//             const_cast<float*>(data.data())
//         )
//     );
// }

void set_excluded_volume_gpu_coefficients(
    const std::vector<float>& coefficients,
    std::size_t qCount,
    int L
)
{
    excludedVolumeModel.set_coefficients_from_positive(
        coefficients,
        qCount,
        L
    );

    hydrationCombinedTermsPrepared = false;
}

void set_multipole_gpu_coefficients(
    const std::vector<float>& coefficients,
    std::size_t qCount,
    int L)
{
    scatteringModel.set_multipoles_from_positive(
        coefficients,
        qCount,
        L
    );

    // These terms depend on the atomic coefficients, so they
    // must be prepared again after the GPU coefficients arrive.
    hydrationCombinedTermsPrepared = false;
}

EMSCRIPTEN_BINDINGS(saxs)
{
    emscripten::register_vector<float>(
        "FloatVector");

    emscripten::function(
        "prepare_debye_gpu",
        &prepare_debye_gpu);

    emscripten::function(
        "get_positions_view", 
        &get_positions_view);
    emscripten::function(
        "get_amplitudes_view", 
        &get_amplitudes_view);

    emscripten::function(
        "get_multipole_intensities",
        &get_multipole_intensities);

    emscripten::function(
        "get_combined_multipole_intensities",
        &get_combined_multipole_intensities
    );

    emscripten::function(
        "get_hydration_combined_multipole_intensities",
        &get_hydration_combined_multipole_intensities
    );
    emscripten::function(
        "get_hydration_combined_multipole_intensities_view",
        &get_hydration_combined_multipole_intensities_view
    );
    emscripten::function(
        "prepare_hydration_combined_multipole_terms",
        &prepare_hydration_combined_multipole_terms
    );
    emscripten::function(
        "get_multipole_L",
        &get_multipole_L
    );
    emscripten::function(
        "get_multipole_gpu_positions_view",
        &get_multipole_gpu_positions_view
    );

    emscripten::function(
        "get_multipole_gpu_harmonics_view",
        &get_multipole_gpu_harmonics_view
    );

    emscripten::function(
        "set_multipole_gpu_coefficients",
        &set_multipole_gpu_coefficients
    );
    emscripten::function(
        "get_excluded_volume_gpu_radial_distances_view",
        &get_excluded_volume_gpu_radial_distances_view
    );

    emscripten::function(
        "get_excluded_volume_gpu_volumes_view",
        &get_excluded_volume_gpu_volumes_view
    );

    emscripten::function(
        "get_excluded_volume_gpu_volume_coefficients_view",
        &get_excluded_volume_gpu_volume_coefficients_view
    );

    // emscripten::function(
    //     "get_excluded_volume_gpu_harmonics_view",
    //     &get_excluded_volume_gpu_harmonics_view
    // );
    emscripten::function(
        "get_excluded_volume_gpu_atom_indices_view",
        &get_excluded_volume_gpu_atom_indices_view
    );
    emscripten::function(
        "set_excluded_volume_gpu_coefficients",
        &set_excluded_volume_gpu_coefficients
    );
}
