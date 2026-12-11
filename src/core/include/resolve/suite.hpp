#pragma once

// Model suites: a released set of checkpoints scored as one model.
//
// A suite is a directory holding a manifest (`manifest.json`) and the weight
// files it names. Each target of the suite is predicted by several members --
// the same recipe trained under different seeds -- and the suite reports, per
// plot, the members' combined prediction beside how far the members agree.
//
// The manifest is the release's contract with whoever scores it:
//
//   * the INPUT CONTRACT: which columns the plots must carry (species names
//     with abundance, taxonomy, coordinates, covariates) and how a raw value is
//     read (the abundance a recorded 0 stands for). Every member checkpoint is
//     checked against it at load, so a suite cannot claim inputs its models
//     were not trained on.
//   * per TARGET: optionally the part of the contract its members read (a
//     model of the survey year cannot read the year), the members (file,
//     seed, SHA-256, size), how their predictions combine (a class vote, a
//     mean, a circular mean of bearings read from one output or from a sine /
//     cosine pair, a spherical mean of latitude / longitude), the output units,
//     whether the target is released or experimental and the limit an
//     experimental release states, and free-form training and validation
//     records (the validation metrics by regime the release reports).
//   * provenance: the engine version that trained the members, the species
//     taxonomy, the training scope and the licence; for a target fine-tuned
//     from another suite (fine_tune.hpp), that suite, the target its members
//     started from, its licence and training scope, and per member the
//     SHA-256 of its parent checkpoint, which the member records too.
//
// Loading verifies every member's checksum before anything is read, so a
// truncated download or a swapped file fails loudly rather than predicting.
//
// Members of one target may be encoded against their own species vocabulary --
// a target trains on the plots where it is recorded, and the vocabulary is
// fitted on those -- and may read their own part of the input contract, so the
// suite encodes the input plots once per distinct vocabulary, data encoding
// and set of columns read, never once per member.
//
// Per plot the suite reports, each on its own:
//   * the combined prediction;
//   * for a vote, the share of members naming the winning class, and the
//     members' mean class probabilities;
//   * for a mean, the members' standard deviation, in the target's units;
//   * for a circular mean, the members' circular standard deviation, in the
//     target's units;
//   * for a spherical mean, the median great-circle distance of the members
//     from the combined point, in kilometres;
//   * how much of the plot's assemblage the target's vocabulary recognises, by
//     distinct species and by abundance (compute_species_recognition).
// None of these is combined into a single support level, and none is a
// calibrated interval: seed spread measures how much the members disagree, not
// how far the combined prediction is from the truth. A single member measures
// no spread, so every dispersion of a one-member target is NaN; the share of
// members naming the winning class is then 1.
//
// A plot none of whose species the target's vocabulary recognises (or with no
// species at all) is not imputed: every member was trained on plots holding
// species it knows, so its output for such a plot reads an input it never saw.
// The target reports the plot as not imputed (SuiteTargetPrediction::imputed)
// and leaves every per-plot output undefined there.
//
// Each combine rule is one SuiteCombineRule (combine_rule): what it reads,
// how it combines, and the columns its prediction is written as. The manifest
// validation, the predictor, suite_prediction_columns and the CLI usage text
// all read that table.

#include "resolve/dataset.hpp"
#include "resolve/gap_fitting.hpp"
#include "resolve/geo.hpp"
#include "resolve/json.hpp"
#include "resolve/predictor.hpp"
#include "resolve/row_source.hpp"
#include "resolve/target_labels.hpp"
#include "resolve/terrain_correction.hpp"
#include "resolve/terrain_source.hpp"
#include "resolve/types.hpp"

#include <torch/torch.h>

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace resolve {

// ============================================================================
// Manifest
// ============================================================================

inline constexpr const char* kSuiteManifestFile = "manifest.json";
inline constexpr const char* kSuiteFormat = "resolve-suite";
// Version 2 adds per-target inputs and the spherical mean, version 3 a
// member's own zero_abundance_as, version 4 the terrain field and the
// per-target terrain correction, version 5 a target's class list and a target
// derived from another suite. A manifest is written as the lowest version
// that holds it, so an older engine still reads one that uses none of these.
inline constexpr int kSuiteFormatVersion = 5;

// The columns a suite reads and how their raw values are interpreted. Column
// names are the defaults a caller's table is read with; a caller whose table
// names them differently renames them through SuiteColumns at predict time.
struct SuiteInputContract {
    std::string plot_id;
    std::string species;
    std::string abundance;   // empty: no abundance column is read
    std::string genus;       // empty: not read
    std::string family;      // empty: not read
    std::string latitude;    // empty: the members read no coordinates
    std::string longitude;
    std::vector<std::string> covariates;    // header columns, in the members' order
    std::vector<std::string> categoricals;  // header columns, in the members' order
    // What an abundance value measures (e.g. "percent cover"). Documentation
    // for the caller; the engine does not convert units.
    std::string abundance_units;
    // The abundance a recorded 0 is read at (DatasetConfig::zero_abundance_as).
    float zero_abundance_as = 0.0f;
    // Anything else the caller must know about the inputs (coordinate
    // reference system, the species naming the vocabulary expects, ...).
    std::string notes;

    [[nodiscard]] bool reads_coordinates() const noexcept { return !latitude.empty(); }
    // True when the members read header-level columns, so a header table is
    // required to score.
    [[nodiscard]] bool needs_header() const noexcept {
        return reads_coordinates() || !covariates.empty() || !categoricals.empty();
    }
};

// The part of the input contract a target's members read. Every column it
// names is one the contract names, and the contract is the union of what its
// targets read. A target that declares none reads the whole contract.
struct SuiteTargetInputs {
    bool coordinates = false;               // reads the contract's latitude / longitude
    std::vector<std::string> covariates;    // contract covariates, in the members' order
    std::vector<std::string> categoricals;  // contract categoricals, in the members' order

    bool operator==(const SuiteTargetInputs&) const = default;
};

// One weight file of a target.
struct SuiteMember {
    int64_t seed = 0;
    std::string file;    // path relative to the suite directory, '/'-separated
    std::string sha256;  // lower-case hex
    int64_t bytes = 0;
    // The abundance a recorded 0 was read at while this member trained, stated
    // for a checkpoint that does not record it (one written before the engine
    // had the setting). Loading compares it with the input contract. Unset for
    // a checkpoint that records its own; when both are given they must agree.
    std::optional<float> zero_abundance_as = std::nullopt;
    // For a member fine-tuned from another suite's member: the SHA-256 of that
    // parent checkpoint, which the member's own checkpoint records
    // (RunMetadata::parent) and loading compares. Empty otherwise.
    std::string parent_sha256 = {};
};

// The suite and target a fine-tuned target's members started from, with the
// terms that suite was released under.
struct SuiteDerivation {
    std::string suite;           // the parent suite's name
    std::string target;          // its target the members started from
    std::string engine_version;  // the engine that trained the parent members
    std::string licence;         // the parent suite's licence
    std::string training_scope;  // the plots the parent members were trained on

    bool operator==(const SuiteDerivation&) const = default;
};

// A file of the release other than a member: its path relative to the suite
// directory ('/'-separated), SHA-256 and size, checked like a member's.
struct SuiteFile {
    std::string file;
    std::string sha256;  // lower-case hex
    int64_t bytes = 0;
};

// One released target.
struct SuiteTarget {
    std::string name;             // the suite's name for it, e.g. "aspect"
    TaskType task = TaskType::Regression;
    SuiteCombine combine = SuiteCombine::Mean;
    // The member checkpoint's target head(s) the prediction is read from: one
    // for a vote or a mean; for a circular mean either one (a bearing in the
    // target's units) or two (its sine and its cosine, in that order); for a
    // spherical mean two (latitude, then longitude, in degrees).
    std::vector<std::string> outputs;
    std::string units;            // e.g. "m", "degrees", "m^2"; empty for classes
    // The columns the members read; unset reads the whole input contract.
    std::optional<SuiteTargetInputs> inputs;
    double period = 0.0;          // circular mean: the length of a full turn
    SuiteTargetStatus status = SuiteTargetStatus::Released;
    std::string limit;            // required for an experimental target
    std::vector<SuiteMember> members;
    // A vote's classes in code order, as the members' checkpoints name them;
    // loading compares them. Empty: not stated.
    std::vector<std::string> classes = {};
    // Set for a target fine-tuned from another suite; every member then
    // states its parent_sha256.
    std::optional<SuiteDerivation> derived_from = std::nullopt;
    // The terrain correction of this target (terrain_correction.hpp): a
    // mean-combined altitude or slope target corrected by an elevation model
    // read at the plot's coordinates. Unset: none.
    std::optional<SuiteFile> terrain_correction;
    json::Value training = json::Value::object();    // free-form record
    json::Value validation = json::Value::object();  // regime -> metrics
};

struct SuiteManifest {
    std::string name;
    std::string description;
    std::string licence;
    std::string engine_version;   // the engine that trained the members
    std::string taxonomy;         // the species naming the vocabularies follow
    std::string training_scope;   // which plots the members were trained on
    SuiteInputContract inputs;
    std::vector<SuiteTarget> targets;
    // The elevation model the terrain corrections read by default: a terrain
    // field file, neural (terrain_field.hpp) or coded (terrain_codec.hpp).
    // Unset: a caller supplies the descriptors (grids or columns).
    std::optional<SuiteFile> terrain_field;

    // Structural validation: every required field present and well-formed,
    // target names unique, combine rule consistent with task and outputs,
    // members with unique seeds and relative paths. Throws std::runtime_error
    // listing every problem found, not just the first.
    void validate() const;

    [[nodiscard]] json::Value to_json() const;
    [[nodiscard]] static SuiteManifest from_json(const json::Value& value);

    [[nodiscard]] const SuiteTarget& target(const std::string& name) const;

    // What a target's members read: its declared inputs, or the whole contract.
    [[nodiscard]] SuiteTargetInputs inputs_of(const SuiteTarget& target) const;

    // The lowest format version that holds this manifest: 5 with a class list
    // or a derived target, 4 with a terrain field or a terrain correction, 3 when a member states its
    // zero_abundance_as, 2 when a target declares its inputs or combines by a
    // spherical mean, else 1.
    [[nodiscard]] int format_version() const;

    // Read `<dir>/manifest.json` and validate it.
    [[nodiscard]] static SuiteManifest read(const std::string& dir);
    // Validate, then write `<dir>/manifest.json`.
    void write(const std::string& dir) const;

    // Fill every member's and terrain file's sha256 and byte count from the
    // files under `dir`.
    // What a release builder calls after listing the files and seeds.
    void seal(const std::string& dir);

    // Problems with the files under `dir`: a member or terrain file that is
    // missing, of the wrong size, or whose digest differs. Empty when the
    // suite is intact. `targets` (suite names) narrows the check to those
    // targets' members and terrain corrections (the terrain field is always
    // checked).
    [[nodiscard]] std::vector<std::string> verify(
        const std::string& dir, const std::vector<std::string>& targets = {}) const;

    // What is wrong with one member's file under `dir` against its entry (of
    // target `target`): missing, another size, another digest. Empty when it
    // matches.
    [[nodiscard]] static std::string member_problem(const std::string& dir, const std::string& target,
                                                    const SuiteMember& member);
};

// ============================================================================
// Input
// ============================================================================

// Renames the contract's columns for a caller whose table spells them
// differently. An unset field keeps the manifest's name. Field names follow
// RoleMapping, as the roles argument of every loader spells them.
struct SuiteColumns {
    std::optional<std::string> plot_id;
    std::optional<std::string> species_id;
    std::optional<std::string> abundance;
    std::optional<std::string> genus;
    std::optional<std::string> family;
    std::optional<std::string> latitude;
    std::optional<std::string> longitude;
    // Replaces the covariate / categorical list; must match the contract's
    // length, since the members' input width is fixed.
    std::optional<std::vector<std::string>> covariates;
    std::optional<std::vector<std::string>> categoricals;
    // Per regression target, the column(s) holding its recorded value -- one,
    // or latitude and longitude for a position. Each target named here gets
    // SuiteTargetPrediction::recorded; with gap fitting
    // (SuitePredictOptions::gap_fitting) these are the targets fitted.
    std::vector<std::pair<std::string, std::vector<std::string>>> recorded;
    // Gap fitting only: the survey-year column of the time axis. Gap fitting
    // reads positions from latitude / longitude above, or the contract's; a
    // suite that reads no coordinates may still name them here for gap
    // fitting alone.
    std::optional<std::string> survey_year;
    // Terrain correction (SuitePredictOptions::terrain) only: the columns
    // holding the elevation-model descriptors (TerrainSourceKind::Columns; an
    // altitude target reads elevation and, when named, elevation_1km, a slope
    // target slope and slope_1km) and the recorded location uncertainty in
    // metres (any source; unset reads every plot as not recorded). The field
    // and grids sources read latitude / longitude above, or the contract's.
    struct Terrain {
        std::optional<std::string> elevation;
        std::optional<std::string> elevation_1km;
        std::optional<std::string> slope;
        std::optional<std::string> slope_1km;
        std::optional<std::string> uncertainty;
    } terrain;
};

// The plots to score: a header table (one row per plot; required when the
// contract reads header columns, and when given it defines which plots are
// scored and their order) and a species table (one row per record), each
// either a CSV path or an in-memory table. No target column is read.
class SuiteInput {
public:
    static SuiteInput csv(std::string header_path, std::string species_path);
    // `header` may be null. Both tables must outlive the SuiteInput.
    static SuiteInput tables(const ColumnTable* header, const ColumnTable& species);

    [[nodiscard]] bool has_header() const noexcept;
    [[nodiscard]] SuiteInput with_header(const ColumnTable& header) const {
        return SuiteInput(TableSource::table(header), species_);
    }
    [[nodiscard]] const TableSource& plot_source() const { return header_ ? *header_ : species_; }


    [[nodiscard]] std::vector<std::string> plot_text(const std::string& id, const std::string& column,
                                                      const std::vector<std::string>& plots) const;
    // Encode the plots in a model's namespace, with `names` resolving the
    // species names against its vocabulary first (ResolveDataset::load).
    [[nodiscard]] ResolveDataset encode(const RoleMapping& roles, const ExternalVocabs& vocabs,
                                        const DatasetConfig& config,
                                        const SpeciesNames* names = nullptr) const;

    // What gap fitting reads about the plots `plot_ids` (read_gap_tables).
    [[nodiscard]] GapTables gap_tables(const GapColumns& columns,
                                       const std::vector<std::string>& plot_ids) const;
    // Numeric plot-level columns of the plots `plot_ids` (read_plot_columns).
    [[nodiscard]] std::vector<std::vector<double>> plot_columns(const std::string& plot_id_column,
                                                                const std::vector<std::string>& columns,
                                                                const std::vector<std::string>& plot_ids,
                                                                const char* role) const;

private:
    SuiteInput(std::optional<TableSource> header, TableSource species)
        : header_(std::move(header)), species_(std::move(species)) {}

    std::optional<TableSource> header_;
    TableSource species_;
};

// ============================================================================
// Prediction
// ============================================================================

struct SuiteLoadOptions {
    torch::Device device = torch::kCPU;
    float vram_fraction = 1.0f;
    // Compare every member's size and SHA-256 with the manifest before loading.
    bool verify_checksums = true;
    // Load only these targets (by suite name); empty loads every target.
    std::vector<std::string> targets;
};

// Where the terrain corrections read their elevation-model descriptors.
struct SuiteTerrainOptions {
    TerrainSourceKind source = TerrainSourceKind::Field;
    // Grids: the directory holding tiles.json (terrain_source.hpp).
    std::string grids;
    // The device the terrain field and the corrections run on.
    torch::Device device = torch::kCPU;
};

// A target's terrain correction: the descriptors it read and its result.
struct SuiteTerrainPrediction {
    TerrainDescriptor descriptor = TerrainDescriptor::Elevation;
    TerrainSourceKind source = TerrainSourceKind::Field;
    torch::Tensor dem;      // (n_plots,) float64, the descriptor at the coordinate
    torch::Tensor dem_1km;  // (n_plots,) float64, the descriptor over 1 km (NaN: not read)
    TerrainCorrectionResult result;
};

struct SuitePredictOptions {
    std::string output_schema;
    int classification_level = 0;  // 0 uses the level named by the target

    SuiteColumns columns;
    int64_t batch_size = 4096;  // per-member forward chunk, as Predictor::predict
    // Keep every member's own prediction in SuiteTargetPrediction::members.
    bool keep_members = false;
    // Gap fitting (gap_fitting.hpp) after combining, for every target
    // columns.recorded names: the default wherever a recorded column is
    // named. Unset fits nothing, and the named targets are only marked
    // (SuiteTargetPrediction::recorded).
    std::optional<GapFittingConfig> gap_fitting = GapFittingConfig{};

    // Whether this call fits gaps: gap fitting is set and a target names its
    // recorded column.
    [[nodiscard]] bool fits_gaps() const { return gap_fitting.has_value() && !columns.recorded.empty(); }
    // Resolve the species names against each target's vocabulary before
    // encoding (name_resolution.hpp): the release's name table and the edits
    // a misspelling may be away. Unset reads every name as written. Gap
    // fitting compares the table's own plots and reads the names as written.
    std::optional<SpeciesNames> names;
    // Terrain correction after combining, for every loaded target the
    // manifest gives one; unset corrects nothing.
    std::optional<SuiteTerrainOptions> terrain;
};

struct SuiteTargetPrediction {
    std::string name;
    TaskType task = TaskType::Regression;
    SuiteCombine combine = SuiteCombine::Mean;
    SuiteTargetStatus status = SuiteTargetStatus::Released;
    std::string limit;
    std::string units;
    // The units of `dispersion`: the target's units for a mean or a circular
    // mean, "km" for a spherical mean, empty for a vote.
    std::string dispersion_units;
    std::vector<std::string> class_names;  // vote: label of each class code
    std::vector<int64_t> member_seeds;

    // Combined prediction: (n_plots,) int64 class code for a vote; (n_plots,)
    // float32 in the target's units for a mean or a circular mean (a bearing
    // in [0, period)); (n_plots, 2) float32 latitude and longitude in degrees
    // for a spherical mean.
    torch::Tensor value;
    // Vote: (n_plots,) float32 share of members naming `value`, in (0, 1].
    torch::Tensor agreement;
    // Vote: (n_plots, n_classes) float32 mean of the members' class
    // probabilities.
    torch::Tensor probabilities;
    // Mean: members' standard deviation (n - 1 denominator). Circular mean:
    // circular standard deviation sqrt(-2 ln R) of the members' bearings, R
    // their mean resultant length. Spherical mean: the median great-circle
    // distance of the members from the combined point. NaN for a single member
    // and where the members' directions cancel. (n_plots,) float32 in
    // `dispersion_units`; undefined for a vote.
    torch::Tensor dispersion;
    // With keep_members: (n_members, n_plots) -- (n_members, n_plots, 2) for a
    // spherical mean -- each member's own prediction in the form of `value`.
    torch::Tensor members;
    // Recognition of each plot by the target's vocabulary, after the names
    // were resolved.
    SpeciesRecognition recognition;
    // (n_plots,) bool: true where the target's vocabulary recognises at least
    // one of the plot's species. Where it is false the plot is not imputed:
    // `value`, `agreement`, `probabilities`, `dispersion`, `members`, the gap
    // fit's value and the terrain-corrected value are NaN there, a class code
    // kUnlabelledClass (-1) and its label empty.
    torch::Tensor imputed;
    // With SuitePredictOptions::names: the names the target's vocabulary read
    // as another token or left unresolved.
    SpeciesNameReport species_names;
    // For a target SuiteColumns::recorded names: (n_plots,) bool, true where
    // the plot records a value (recorded_plots), so `value` is imputed where
    // it is false. Undefined for any other target.
    torch::Tensor recorded;
    // With gap fitting for this target: `value` combined with the dataset's
    // own complete plots, the method per plot and the report. `value` itself
    // is left as the members' combined prediction.
    std::optional<GapFit> gap_fit;
    // With terrain correction for this target: the corrected value beside
    // `value`, the weight each source received and the descriptors read.
    std::optional<SuiteTerrainPrediction> terrain;
};

struct SuitePredictions {
    std::vector<std::string> plot_ids;
    std::vector<SuiteTargetPrediction> targets;
    json::Value output;

    [[nodiscard]] const SuiteTargetPrediction& target(const std::string& name) const;
};

// The combination rules on their own, over a (n_members, n_plots) stack of
// member predictions. Shared by SuitePredictor and exposed so a caller holding
// member predictions from elsewhere combines them identically. Every
// dispersion is NaN for a single member, which measures no spread.
struct CombinedPrediction {
    torch::Tensor value;
    torch::Tensor agreement;   // vote only
    torch::Tensor dispersion;  // mean / circular / spherical mean only
};
// Vote over int64 class codes. A tie between classes with the most votes goes
// to the one with the highest mean probability when `mean_probabilities`
// ((n_plots, n_classes), the members' mean class probabilities) is given, and
// to the lowest code otherwise or where those probabilities tie too.
[[nodiscard]] CombinedPrediction combine_vote(const torch::Tensor& member_codes,
                                              int64_t n_classes,
                                              const torch::Tensor& mean_probabilities = {});
[[nodiscard]] CombinedPrediction combine_mean(const torch::Tensor& member_values);
// Bearings in [0, period) (any real value is reduced modulo the period).
// Where the members' unit vectors cancel (mean resultant length below
// kCancelledResultant) the combined bearing and its spread are NaN.
[[nodiscard]] CombinedPrediction combine_circular(const torch::Tensor& member_bearings,
                                                  double period);
// Points on the sphere: a (n_members, n_plots, 2) stack of latitude and
// longitude in degrees. The combined point is the members' mean unit vector
// projected back onto the sphere, as (n_plots, 2) latitude / longitude in
// degrees; its dispersion is the median great-circle distance of the members
// from it, in km (NaN for a single member). Where the members' vectors cancel
// (mean resultant length below kCancelledResultant) the combined point is
// undefined and both are NaN.
[[nodiscard]] CombinedPrediction combine_spherical(const torch::Tensor& member_coordinates);
// A member's bearing from its sine and cosine outputs, in [0, period). The
// pair need not have unit length: the network's two outputs are read as a
// direction.
[[nodiscard]] torch::Tensor bearing_from_components(const torch::Tensor& sine,
                                                    const torch::Tensor& cosine,
                                                    double period);

// The mean resultant length below which the members' unit vectors of a
// circular or spherical mean count as cancelling: they name no direction.
inline constexpr double kCancelledResultant = 1e-12;

// ============================================================================
// Combine rules
// ============================================================================

// The units of a rule's dispersion: none (a vote reports agreement), the
// target's own, or kilometres.
enum class DispersionUnits { None, TargetUnits, Kilometres };

// What one member contributes to a target: its prediction in the form of
// SuiteTargetPrediction::value, and for a vote its class probabilities.
struct SuiteMemberOutput {
    torch::Tensor value;
    torch::Tensor probabilities;
};

// One combine rule. A manifest target is checked against it, the predictor
// reads and combines member outputs through it, and its prediction is laid out
// as columns from it (suite_prediction_columns, the CLI and its usage text).
struct SuiteCombineRule {
    SuiteCombine combine;
    const char* noun;          // "a vote"
    TaskType task;             // the task of the heads it reads
    const char* combines;      // what it combines, for messages: "class predictions"
    std::size_t min_outputs;   // heads read, inclusive bounds
    std::size_t max_outputs;
    const char* outputs;       // the heads in words: "one output"
    bool needs_period;         // reads SuiteTarget::period
    const char* required_units;  // the units its outputs must be in; null: any
    int format_version;        // the first manifest format that holds it
    DispersionUnits dispersion_units;
    // Column suffixes of the combined value: one column, or one per component
    // (latitude, longitude). A classification rule writes the label under the
    // target's name and the code, agreement and probabilities beside it.
    std::array<const char*, 2> value_columns;
    const char* dispersion_column;   // suffix; null for a vote
    const char* dispersion_meaning;  // in words, for the usage text
    SuiteMemberOutput (*extract)(const SuiteTarget& target, const ResolvePredictions& member);
    // `mean_probabilities` is the members' mean class probabilities for a
    // vote and undefined otherwise.
    CombinedPrediction (*combine_members)(const torch::Tensor& members,
                                          const torch::Tensor& mean_probabilities,
                                          const SuiteTarget& target);

    [[nodiscard]] std::size_t n_value_columns() const noexcept {
        return value_columns[1] == nullptr ? 1 : 2;
    }
};

// Every rule, in SuiteCombine order, and the rule of one combine.
[[nodiscard]] std::span<const SuiteCombineRule> suite_combine_rules();
[[nodiscard]] const SuiteCombineRule& combine_rule(SuiteCombine combine);

// ============================================================================
// Predictions as columns
// ============================================================================

// One named column of a suite prediction table: text (plot IDs, class
// labels), integers (class codes), logicals (0 / 1: whether a plot records a
// value) or numbers (NaN where undefined).
struct SuiteColumn {
    enum class Kind { Text, Integer, Logical, Number };
    std::string name;
    Kind kind = Kind::Number;
    bool probability = false;  // a class-probability column
    std::vector<std::string> text;
    std::vector<int64_t> integers;
    std::vector<uint8_t> logical;
    std::vector<float> numbers;
};

// The predictions as one row per plot: `plot_id`, then per target in order
// the prediction (for a classification rule `<t>` the class label, `<t>_code`
// and `<t>_agreement`, with `probabilities` `<t>_prob_<label>` per class; for
// a spherical mean `<t>_latitude` and `<t>_longitude`), its dispersion
// (`<t>_sd`, `<t>_circular_sd`, `<t>_spread_km`), `<t>_imputed`,
// `<t>_n_species`, `<t>_n_recognised`, `<t>_recognised_share`,
// `<t>_recognised_abundance_share`,
// and with kept members `<t>_fit<N>` per member (a label for a vote,
// `_latitude` / `_longitude` for a spherical mean). A gap-fitted target adds
// `<t>_fitted` (`<t>_fitted_latitude` / `<t>_fitted_longitude`) and
// `<t>_fit_method` after its prediction and dispersion, and a target with
// recorded values but no gap fit `<t>_recorded` there instead (the fit
// method, "recorded" or a method, already says which plots record it); a
// terrain-corrected target
// `<t>_terrain`, `<t>_terrain_w_resolve`, `<t>_terrain_w_dem`,
// `<t>_terrain_w_dem_1km`, `<t>_dem` and `<t>_dem_1km` after those. A class code is labelled
// by class_label, and kUnlabelledClass (a plot not imputed) by an empty text
// cell, which every binding reads as missing. The CLI writes this table, and
// the Python and R data frames are built from it.
[[nodiscard]] std::vector<SuiteColumn> suite_prediction_columns(const SuitePredictions& predictions,
                                                                bool probabilities);

// ============================================================================
// Derived suites
// ============================================================================

// One member of a derived target: a fine-tuned checkpoint and its seed.
struct DerivedSuiteMember {
    std::string checkpoint;
    int64_t seed = 0;
};

// One target of a derived suite and how the release describes it.
struct DerivedSuiteTarget {
    std::string name;                  // the suite's name for it
    // The checkpoints' heads it reads; empty reads the head named `name`.
    std::vector<std::string> outputs;
    // Unset: a vote for a classification head, a mean for a regression head.
    std::optional<SuiteCombine> combine = std::nullopt;
    double period = 0.0;               // circular mean only
    std::string units;
    SuiteTargetStatus status = SuiteTargetStatus::Released;
    std::string limit;                 // required for an experimental target
    std::vector<DerivedSuiteMember> members = {};
    json::Value training = json::Value::object();
    json::Value validation = json::Value::object();
};

// A suite of fine-tuned checkpoints, released beside the suite they started
// from.
struct DerivedSuiteSpec {
    std::string parent;          // the directory of the suite the members started from
    std::string name;
    std::string description;
    std::string licence;
    std::string training_scope;  // the plots the fine-tuned members were trained on
    std::vector<DerivedSuiteTarget> targets;
};

// Release fine-tuned checkpoints (Trainer::init_from from a member of the
// suite in `spec.parent`) as a suite in `dir`: copy each member to
// members/<target>/seed_<seed>.pt, and write a manifest whose input contract
// is the part of the parent's its targets read, with each target derived from
// the parent target its members started from (derived_from, each member's
// parent_sha256), a vote's class list, and the parent's taxonomy. The
// manifest is sealed, and the suite is loaded once (SuitePredictor::load) so
// every member is checked against it. Returns the manifest written.
//
// Throws std::invalid_argument when `dir` already holds a manifest, and for a
// member that records no parent, one started from another suite or from a
// checkpoint that is not the parent suite's member of the seed it records, or
// members of one target started from different parent targets.
SuiteManifest write_derived_suite(const std::string& dir, const DerivedSuiteSpec& spec);

// A derived-suite spec from JSON: an object with parent, name, description,
// licence, training_scope and targets, each target an object with name,
// members (objects with checkpoint and seed) and optionally outputs, combine,
// period, units, status, limit, training and validation. A member the format
// does not define is an error. What the C ABI and R hand over.
[[nodiscard]] DerivedSuiteSpec derived_suite_spec_from_json(const json::Value& value);

class SuitePredictor {
public:
    // Load the suite in `dir`: read and validate the manifest, verify the
    // members' checksums, load every member, and check each against the
    // manifest (its heads, their tasks, the input contract).
    static SuitePredictor load(const std::string& dir, const SuiteLoadOptions& options = {});

    [[nodiscard]] const SuiteManifest& manifest() const noexcept { return manifest_; }
    [[nodiscard]] const std::string& directory() const noexcept { return dir_; }
    // The suite targets loaded, in manifest order.
    [[nodiscard]] std::vector<std::string> target_names() const;
    // How many distinct encodings the loaded members need (one dataset each).
    [[nodiscard]] std::size_t n_encodings() const noexcept { return encodings_.size(); }
    // The species vocabulary a loaded target's members read, as a checkpoint
    // orders it ([0] = "<UNK>"): what its names resolve against.
    [[nodiscard]] const std::vector<std::string>& species_vocabulary(const std::string& target) const;

    [[nodiscard]] SuitePredictions predict(const SuiteInput& input,
                                           const SuitePredictOptions& options = {});

    SuitePredictor(SuitePredictor&&) noexcept;
    SuitePredictor& operator=(SuitePredictor&&) noexcept;
    ~SuitePredictor();

private:
    struct Member;
    struct Encoding;
    struct LoadedTarget;

    SuitePredictor();

    // The caller's columns for the whole contract. With `gap_fitting`, a
    // latitude / longitude the contract does not read may be named: gap
    // fitting reads it, the members do not.
    [[nodiscard]] RoleMapping roles_for(const SuiteColumns& columns, bool gap_fitting) const;
    // The index in targets_ of each target SuiteColumns::recorded names, in
    // its order, checked against the target's combine rule.
    [[nodiscard]] std::vector<std::size_t> recorded_targets(const SuiteColumns& columns) const;
    // SuiteTargetPrediction::recorded of every target the columns name a
    // recorded value for, read from the input's plot-level columns.
    void mark_recorded(const SuiteInput& input, const SuiteColumns& columns,
                       SuitePredictions& result) const;
    // Gap fitting over the combined predictions of every target the columns
    // name a recorded value for; sets their `recorded` too.
    void fit_gaps(const SuiteInput& input, const SuiteColumns& columns,
                  const GapFittingConfig& config, SuitePredictions& result) const;
    // Terrain correction of every loaded target the manifest gives one.
    void correct_terrain(const SuiteInput& input, const SuiteColumns& columns,
                         const SuiteTerrainOptions& options, SuitePredictions& result) const;
    // The part of `roles` an encoding's members read.
    [[nodiscard]] RoleMapping roles_for(const RoleMapping& roles, const Encoding& encoding) const;

    std::string dir_;
    SuiteManifest manifest_;
    std::vector<std::unique_ptr<Encoding>> encodings_;
    std::vector<LoadedTarget> targets_;
    // The suite's terrain field, opened at the first terrain correction that
    // reads it, on the device that correction asked for.
    mutable std::shared_ptr<TerrainSource> terrain_field_;
    mutable torch::Device terrain_field_device_ = torch::kCPU;
};

}  // namespace resolve
