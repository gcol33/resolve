#pragma once

// Field registries for the engine's configuration structs.
//
// A configuration field is read by the struct, the checkpoint writer and
// reader, the C-ABI value-tree parser/emitter, the nanobind binding, the JSON
// sidecar, `resolve info` and the CLI flags. Each struct gets ONE list. A row
// names the member and the checkpoint key it serializes under; the C-ABI
// value-tree key, the Python attribute name, the JSON key and the `resolve info`
// label are the member name itself. Every consumer is a visitor over that list:
//
//   save_model_config / load_model_config, save_train_config /
//   load_train_config, save_schema / load_schema
//                        -> archive write / read visitors (checkpoint.cpp)
//   parse_*_config, *_config_to_value
//                        -> value-tree read / write visitors (resolve_capi.cpp)
//   register_types       -> def_rw visitor (python/src/bindings_types.cpp)
//   checkpoint_description
//                        -> JSON visitor (checkpoint.cpp), which the sidecar
//                           writes and `resolve info` prints
//   train_spec / read_*_flags
//                        -> CLI flag writer / reader (cli/config_flags.hpp)
//
// Two things are then guaranteed at COMPILE time, not by review:
//
//   1. A member added to a struct without a row fails the build. Each
//      RESOLVE_DEFINE_FIELD_REGISTRY emits a static_assert comparing the row
//      count against the struct's aggregate arity.
//   2. A row whose type no visitor handles fails the build. Every visitor
//      dispatches with `if constexpr` over a closed set of field types and
//      static_asserts on the fallthrough.
//
// Adding a field is therefore one struct member plus one row, and the compiler
// finds every consumer that has to say something about it.
//
// The checkpoint key column is what existing checkpoints hold: a renamed key
// silently drops the field on load of an existing checkpoint, so the spellings
// do not change. A row with an empty key is not persisted.

#include "resolve/aggregate_arity.hpp"
#include "resolve/types.hpp"
#include "resolve/dataset.hpp"
#include "resolve/enum_names.hpp"
#include "resolve/fine_tune.hpp"
#include "resolve/gap_fitting.hpp"
#include "resolve/pretraining.hpp"
#include "resolve/retrieval.hpp"
#include "resolve/terrain_correction.hpp"
#include "resolve/terrain_codec.hpp"
#include "resolve/terrain_field.hpp"
#include "resolve/trainer.hpp"
#include "resolve/vae.hpp"

#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace resolve {

namespace registry_detail {

// Dependent false, so a visitor's `else static_assert(...)` fallthrough only
// fires for a type that actually reaches it.
template <typename>
inline constexpr bool always_false = false;

}  // namespace registry_detail

// True for a list of one enum's values (a field naming several variants, each
// spelled through enum_names.hpp wherever the list crosses a text boundary).
template <typename T>
inline constexpr bool is_enum_vector_v = false;
template <typename E>
inline constexpr bool is_enum_vector_v<std::vector<E>> = std::is_enum_v<E>;

// True for a struct that has a field registry below, i.e. one a visitor can
// recurse into. Specialized by RESOLVE_DEFINE_FIELD_REGISTRY.
template <typename T>
inline constexpr bool is_registered_config_v = false;

// ============================================================================
// Registry definition machinery
// ============================================================================

// One row -> one visitor call. `visitor(member_name, checkpoint_key, member)`.
#define RESOLVE_FIELD_VISIT(member, key) visitor(#member, key, cfg.member);
#define RESOLVE_FIELD_COUNT(member, key) +1

// Emit the visitor entry points, the row count, and the arity guard for one
// struct. `LIST` is the struct's RESOLVE_*_FIELDS macro, passed by name.
#define RESOLVE_DEFINE_FIELD_REGISTRY(Struct, LIST)                            \
    template <typename V>                                                      \
    void for_each_field(Struct& cfg, V&& visitor) {                            \
        LIST(RESOLVE_FIELD_VISIT)                                              \
    }                                                                          \
    template <typename V>                                                      \
    void for_each_field(const Struct& cfg, V&& visitor) {                      \
        LIST(RESOLVE_FIELD_VISIT)                                              \
    }                                                                          \
    inline constexpr std::size_t field_registry_size(const Struct*) {          \
        return 0 LIST(RESOLVE_FIELD_COUNT);                                    \
    }                                                                          \
    template <>                                                                \
    inline constexpr bool is_registered_config_v<Struct> = true;               \
    static_assert(                                                             \
        (0 LIST(RESOLVE_FIELD_COUNT)) ==                                       \
            registry_detail::aggregate_field_count<Struct>(),                  \
        #Struct " has a member with no row in its field registry (or a row "   \
        "with no member). Every field appears exactly once in the "            \
        "RESOLVE_*_FIELDS list for " #Struct "; that list drives checkpoint "  \
        "save/load, the C-ABI value tree, the Python bindings, the JSON "      \
        "sidecar and `resolve info`.");

// ============================================================================
// Architecture sub-config registries
// ============================================================================
//
// The checkpoint namespace is flat, so each sub-config's keys carry a prefix
// ("ft_", "tabnet_", "excel_", ...).

#define RESOLVE_FT_TRANSFORMER_CONFIG_FIELDS(F) \
    F(d_model,           "ft_d_model")          \
    F(n_heads,           "ft_n_heads")          \
    F(n_layers,          "ft_n_layers")         \
    F(attention_dropout, "ft_attention_dropout") \
    F(ffn_dropout,       "ft_ffn_dropout")      \
    F(ffn_multiplier,    "ft_ffn_multiplier")   \
    F(pre_norm,          "ft_pre_norm")

RESOLVE_DEFINE_FIELD_REGISTRY(FTTransformerConfig, RESOLVE_FT_TRANSFORMER_CONFIG_FIELDS)

#define RESOLVE_TABNET_CONFIG_FIELDS(F)                    \
    F(n_steps,              "tabnet_n_steps")              \
    F(n_d,                  "tabnet_n_d")                  \
    F(n_a,                  "tabnet_n_a")                  \
    F(relaxation_factor,    "tabnet_relaxation_factor")    \
    F(sparsity_coefficient, "tabnet_sparsity_coefficient") \
    F(virtual_batch_size,   "tabnet_virtual_batch_size")   \
    F(use_sparsemax,        "tabnet_use_sparsemax")

RESOLVE_DEFINE_FIELD_REGISTRY(TabNetConfig, RESOLVE_TABNET_CONFIG_FIELDS)

#define RESOLVE_SAINT_CONFIG_FIELDS(F)                             \
    F(d_model,                  "saint_d_model")                   \
    F(n_heads,                  "saint_n_heads")                   \
    F(n_layers,                 "saint_n_layers")                  \
    F(attention_dropout,        "saint_attention_dropout")         \
    F(use_row_attention,        "saint_use_row_attention")         \
    F(row_attention_rows,       "saint_row_attention_rows")

RESOLVE_DEFINE_FIELD_REGISTRY(SAINTConfig, RESOLVE_SAINT_CONFIG_FIELDS)

// gnn_type's key carries no prefix; the member name already names the family.
#define RESOLVE_GNN_CONFIG_FIELDS(F)             \
    F(gnn_type,          "gnn_type")             \
    F(n_layers,          "gnn_n_layers")         \
    F(hidden_dim,        "gnn_hidden_dim")       \
    F(n_heads,           "gnn_n_heads")          \
    F(k_neighbors,       "gnn_k_neighbors")      \
    F(graph_mode,        "gnn_graph_mode")       \
    F(edge_dropout,      "gnn_edge_dropout")     \
    F(use_edge_features, "gnn_use_edge_features")

RESOLVE_DEFINE_FIELD_REGISTRY(GNNConfig, RESOLVE_GNN_CONFIG_FIELDS)

#define RESOLVE_TRAIT_NET_CONFIG_FIELDS(F)                  \
    F(env_dim,              "trait_env_dim")                \
    F(trait_dim,            "trait_trait_dim")              \
    F(interaction_dim,      "trait_interaction_dim")        \
    F(interaction,          "trait_interaction")            \
    F(shared_trait_encoder, "trait_shared_trait_encoder")

RESOLVE_DEFINE_FIELD_REGISTRY(TraitNetConfig, RESOLVE_TRAIT_NET_CONFIG_FIELDS)

#define RESOLVE_EXCELFORMER_CONFIG_FIELDS(F)                 \
    F(d_model,              "excel_d_model")                 \
    F(n_heads,              "excel_n_heads")                 \
    F(n_layers,             "excel_n_layers")                \
    F(attention_dropout,    "excel_attention_dropout")       \
    F(ffn_multiplier,       "excel_ffn_multiplier")          \
    F(importance_threshold, "excel_importance_threshold")    \
    F(pre_norm,             "excel_pre_norm")

RESOLVE_DEFINE_FIELD_REGISTRY(ExcelFormerConfig, RESOLVE_EXCELFORMER_CONFIG_FIELDS)

#define RESOLVE_HETEROGENEOUS_GNN_CONFIG_FIELDS(F)                    \
    F(hidden_dim,             "hgnn_hidden_dim")                      \
    F(output_dim,             "hgnn_output_dim")                      \
    F(n_layers,               "hgnn_n_layers")                        \
    F(n_edge_types,           "hgnn_n_edge_types")                    \
    F(n_heads,                "hgnn_n_heads")                         \
    F(dropout,                "hgnn_dropout")                         \
    F(k_cooccurrence,         "hgnn_k_cooccurrence")                  \
    F(cooccurrence_threshold, "hgnn_cooccurrence_threshold")          \
    F(use_taxonomic_edges,    "hgnn_use_taxonomic_edges")             \
    F(use_cooccurrence_edges, "hgnn_use_cooccurrence_edges")

RESOLVE_DEFINE_FIELD_REGISTRY(HeterogeneousGNNConfig,
                              RESOLVE_HETEROGENEOUS_GNN_CONFIG_FIELDS)

#define RESOLVE_TABM_CONFIG_FIELDS(F)      \
    F(enabled,     "tabm_enabled")         \
    F(n_ensembles, "tabm_n_ensembles")     \
    F(aggregation, "tabm_aggregation")

RESOLVE_DEFINE_FIELD_REGISTRY(TabMConfig, RESOLVE_TABM_CONFIG_FIELDS)

// A branch is only ever serialized inside a numbered block, so its keys are the
// bare member names and the block prefix is supplied at write/read time (see
// parallel_branch_prefix below).
#define RESOLVE_PARALLEL_BRANCH_CONFIG_FIELDS(F) \
    F(hidden_dims,   "hidden_dims")              \
    F(activation,    "activation")               \
    F(normalization, "normalization")            \
    F(dropout,       "dropout")                  \
    F(branch_weight, "branch_weight")

RESOLVE_DEFINE_FIELD_REGISTRY(ParallelBranchConfig,
                              RESOLVE_PARALLEL_BRANCH_CONFIG_FIELDS)

// `branches` is variable-length: the key below holds the branch COUNT, and each
// branch's fields follow under parallel_branch_<i>_.
#define RESOLVE_PARALLEL_LAYERS_CONFIG_FIELDS(F)     \
    F(enabled,         "parallel_enabled")           \
    F(branches,        "parallel_n_branches")        \
    F(aggregation,     "parallel_aggregation")       \
    F(attention_heads, "parallel_attention_heads")   \
    F(use_residual,    "parallel_use_residual")

RESOLVE_DEFINE_FIELD_REGISTRY(ParallelLayersConfig,
                              RESOLVE_PARALLEL_LAYERS_CONFIG_FIELDS)

// Checkpoint key prefix for branch i. Paired with the "parallel_n_branches"
// count key above; both sides of the round-trip build the prefix here.
inline std::string parallel_branch_prefix(std::size_t i) {
    return "parallel_branch_" + std::to_string(i) + "_";
}

// ============================================================================
// ModelConfig
// ============================================================================
//
// ModelConfig's own fields serialize under their bare member names; the nine
// sub-config members recurse into the registries above, which carry their own
// prefixed keys (so the key column here is unused for those rows and repeats the
// member name).

#define RESOLVE_MODEL_CONFIG_FIELDS(F)                      \
    F(species_encoding,      "species_encoding")            \
    F(uses_explicit_vector,  "uses_explicit_vector")        \
    F(hash_dim,              "hash_dim")                    \
    F(species_embed_dim,     "species_embed_dim")           \
    F(genus_emb_dim,         "genus_emb_dim")               \
    F(family_emb_dim,        "family_emb_dim")              \
    F(categorical_embed_dim, "categorical_embed_dim")       \
    F(top_k,                 "top_k")                       \
    F(top_k_species,         "top_k_species")               \
    F(n_taxonomy_slots,      "n_taxonomy_slots")            \
    F(hidden_dims,           "hidden_dims")                 \
    F(dropout,               "dropout")                     \
    F(moe_routing,           "moe_routing")                 \
    F(n_experts,             "n_experts")                   \
    F(expert_hidden_dims,    "expert_hidden_dims")          \
    F(moe_top_k,             "moe_top_k")                   \
    F(moe_noise_std,         "moe_noise_std")               \
    F(moe_aux_loss_weight,   "moe_aux_loss_weight")         \
    F(moe_placement,         "moe_placement")               \
    F(activation,            "activation")                  \
    F(normalization,         "normalization")               \
    F(norm_groups,           "norm_groups")                 \
    F(use_residual,          "use_residual")                \
    F(leaky_relu_slope,      "leaky_relu_slope")            \
    F(elu_alpha,             "elu_alpha")                   \
    F(head_hidden_dims,      "head_hidden_dims")            \
    F(head_activation,       "head_activation")             \
    F(head_dropout,          "head_dropout")                \
    F(encoder_architecture,  "encoder_architecture")        \
    F(ft_transformer,        "ft_transformer")              \
    F(tabnet,                "tabnet")                      \
    F(saint,                 "saint")                       \
    F(gnn,                   "gnn")                         \
    F(trait_net,             "trait_net")                   \
    F(excelformer,           "excelformer")                 \
    F(heterogeneous_gnn,     "heterogeneous_gnn")           \
    F(parallel_layers,       "parallel_layers")             \
    F(tabm,                  "tabm")                        \
    F(cover_dropout,         "cover_dropout")               \
    F(plot_totals,           "plot_totals")                 \
    F(plot_totals_dropout,   "plot_totals_dropout")         \
    F(freeze_composition,    "freeze_composition")          \
    F(freeze_encoder,        "freeze_encoder")              \
    F(d_model,              "d_model")                     \
    F(n_heads,               "n_heads")                     \
    F(n_attention_layers,    "n_attention_layers")          \
    F(transformer_ff_dim,    "transformer_ff_dim")          \
    F(transformer_pooling,   "transformer_pooling")         \
    F(transformer_dropout,   "transformer_dropout")

RESOLVE_DEFINE_FIELD_REGISTRY(ModelConfig, RESOLVE_MODEL_CONFIG_FIELDS)

// The keys load_model_config demands rather than defaulting. Every checkpoint
// carries them, so their absence means a truncated or foreign archive, and
// quietly substituting a default would build a differently-shaped model whose
// weights then fail to load with a shape error far from the cause.
inline constexpr const char* kRequiredModelConfigKeys[] = {
    "species_encoding", "uses_explicit_vector", "hash_dim", "species_embed_dim",
    "genus_emb_dim", "family_emb_dim", "top_k", "top_k_species",
    "n_taxonomy_slots", "dropout", "hidden_dims",
};

// ============================================================================
// DatasetConfig
// ============================================================================
//
// A checkpoint carries the loader settings as ResolveSchema::dataset_config,
// under schema_* keys. A key a checkpoint does not carry keeps the value of
// unrecorded_dataset_config() (types.hpp), the value the engine used before the
// setting existed. species_encoding, hash_dim and top_k also size the model and
// travel in the ModelConfig too, which is authoritative for them: load_schema
// takes them from the checkpoint's ModelConfig when it is given one.

#define RESOLVE_DATASET_CONFIG_FIELDS(F)                       \
    F(species_encoding,       "schema_species_encoding")       \
    F(hash_dim,               "schema_hash_dim")               \
    F(top_k,                  "schema_top_k")                  \
    F(top_k_species,          "schema_top_k_species")          \
    F(selection,              "schema_selection")              \
    F(representation,         "schema_representation")         \
    F(normalization,          "schema_normalization")          \
    F(aggregation,            "schema_aggregation")            \
    F(track_unknown_fraction, "schema_track_unknown_fraction") \
    F(track_unknown_count,    "schema_track_unknown_count")    \
    F(use_taxonomy,           "schema_use_taxonomy")           \
    F(use_cuda_hash,          "schema_use_cuda_hash")          \
    F(pool_weighting,         "schema_pool_weighting")         \
    F(pool_species_cap,       "schema_pool_species_cap")       \
    F(species_budget,         "schema_species_budget")         \
    F(missing_values,         "schema_missing_values")         \
    F(zero_abundance_as,      "schema_zero_abundance_as")

RESOLVE_DEFINE_FIELD_REGISTRY(DatasetConfig, RESOLVE_DATASET_CONFIG_FIELDS)

// The two loader keys every checkpoint has carried. Both widen the continuous
// block, so their absence means a truncated or foreign archive, and
// load_schema refuses it rather than building a model of another width.
inline constexpr const char* kRequiredDatasetConfigKeys[] = {
    "schema_track_unknown_fraction", "schema_track_unknown_count",
};

// ============================================================================
// TrainConfig
// ============================================================================
//
// save_train_config persists the hyperparameters that define the recipe; the
// device, the checkpoint destination, the AMP / cuDNN switches and the log
// callback describe the machine the run happened on rather than the recipe, so
// they carry an empty key and stay out of the archive (they still cross the
// C-ABI value tree, which is a live config, and the Python bindings). The
// callback is not marshalable anywhere and every visitor skips it by type.
//
// phase_boundaries is a pair and occupies two keys: the row's key is the stem,
// with "1" and "2" appended.

#define RESOLVE_TRAIN_CONFIG_FIELDS(F)                  \
    F(batch_size,          "train_batch_size")          \
    F(max_epochs,          "train_max_epochs")          \
    F(patience,            "train_patience")            \
    F(fixed_epochs,        "train_fixed_epochs")        \
    F(selection_metric,    "train_selection_metric")    \
    F(lr,                  "train_lr")                  \
    F(weight_decay,        "train_weight_decay")        \
    F(phase_boundaries,    "train_phase_boundary_")     \
    F(loss_config,         "train_loss_config")         \
    F(device,              "")                          \
    F(lr_scheduler,        "train_lr_scheduler")        \
    F(lr_step_size,        "train_lr_step_size")        \
    F(lr_gamma,            "train_lr_gamma")            \
    F(lr_min,              "train_lr_min")              \
    F(lr_plateau_factor,   "train_lr_plateau_factor")   \
    F(lr_plateau_patience, "train_lr_plateau_patience") \
    F(lr_plateau_threshold, "train_lr_plateau_threshold") \
    F(lr_plateau_cooldown, "train_lr_plateau_cooldown") \
    F(warmup_steps,        "train_warmup_steps")        \
    F(warmup_epochs,       "train_warmup_epochs")       \
    F(band_thresholds,     "train_band_thresholds")     \
    F(band_threshold,      "train_band_threshold")      \
    F(nca_temperature,     "train_nca_temperature")     \
    F(nca_neighbors,       "train_nca_neighbors")       \
    F(nca_weight,          "train_nca_weight")          \
    F(checkpoint_dir,      "")                          \
    F(checkpoint_every,    "")                          \
    F(log,                 "")                          \
    F(use_amp,             "")                          \
    F(amp_init_scale,      "")                          \
    F(amp_growth_factor,   "")                          \
    F(amp_backoff_factor,  "")                          \
    F(amp_growth_interval, "")                          \
    F(cudnn_benchmark,     "")                          \
    F(allow_tf32,          "")                          \
    F(vram_fraction,       "train_vram_fraction")       \
    F(batch_size_floor,    "train_batch_size_floor")

RESOLVE_DEFINE_FIELD_REGISTRY(TrainConfig, RESOLVE_TRAIN_CONFIG_FIELDS)

// ============================================================================
// Call settings that are not persisted
// ============================================================================
//
// These configure one call -- a cross-validation, a pretraining run, a
// retrieval -- rather than describe a checkpoint, so every key is empty. They
// still have registries: the C-ABI value tree reads and checks them and the
// Python attributes are bound from them, like the persisted structs.

#define RESOLVE_SPATIAL_BLOCK_CONFIG_FIELDS(F) \
    F(lat_size, "")                            \
    F(lon_size, "")                            \
    F(balance,  "")

RESOLVE_DEFINE_FIELD_REGISTRY(SpatialBlockConfig, RESOLVE_SPATIAL_BLOCK_CONFIG_FIELDS)

#define RESOLVE_RETRIEVAL_CONFIG_FIELDS(F) \
    F(k_neighbors, "")                     \
    F(alpha,       "")                     \
    F(temperature, "")

RESOLVE_DEFINE_FIELD_REGISTRY(RetrievalConfig, RESOLVE_RETRIEVAL_CONFIG_FIELDS)

#define RESOLVE_GAP_FITTING_CONFIG_FIELDS(F) \
    F(fixed_methods,   "")                   \
    F(candidates,      "")                   \
    F(k_grid,          "")                   \
    F(spatial,         "")                   \
    F(matching_seed,   "")                   \
    F(n_folds,         "")                   \
    F(max_fold_share,  "")                   \
    F(matching_sample, "")

RESOLVE_DEFINE_FIELD_REGISTRY(GapFittingConfig, RESOLVE_GAP_FITTING_CONFIG_FIELDS)

// Recorded in the fine-tuned checkpoint as its ParentRecord, not as keys.
#define RESOLVE_INIT_FROM_CONFIG_FIELDS(F) \
    F(reuse,        "")                    \
    F(suite_target, "")                    \
    F(suite_seed,   "")

RESOLVE_DEFINE_FIELD_REGISTRY(InitFromConfig, RESOLVE_INIT_FROM_CONFIG_FIELDS)

// Persisted in the terrain correction file (terrain_correction.hpp), so the
// keys carry the settings a fitted correction was trained with.
#define RESOLVE_TERRAIN_CORRECTION_CONFIG_FIELDS(F)           \
    F(scale,           "terrain_correction_scale")            \
    F(offset_fraction, "terrain_correction_offset_fraction")  \
    F(hidden_dim,      "terrain_correction_hidden_dim")       \
    F(n_layers,        "terrain_correction_n_layers")         \
    F(epochs,          "terrain_correction_epochs")           \
    F(batch_size,      "terrain_correction_batch_size")       \
    F(lr,              "terrain_correction_lr")               \
    F(weight_decay,    "terrain_correction_weight_decay")     \
    F(dem_1km_dropout, "terrain_correction_dem_1km_dropout")  \
    F(seed,            "terrain_correction_seed")             \
    F(device,          "")

RESOLVE_DEFINE_FIELD_REGISTRY(TerrainCorrectionConfig, RESOLVE_TERRAIN_CORRECTION_CONFIG_FIELDS)

// Persisted in every terrain tile pack and field file (terrain_field.hpp).
#define RESOLVE_TERRAIN_FIELD_CONFIG_FIELDS(F) \
    F(levels,               "terrain_field_levels")              \
    F(log2_table_size,      "terrain_field_log2_table_size")     \
    F(features,             "terrain_field_features")            \
    F(coarsest_resolution,  "terrain_field_coarsest_resolution") \
    F(finest_fraction,      "terrain_field_finest_fraction")     \
    F(hidden_dim,           "terrain_field_hidden_dim")          \
    F(n_layers,             "terrain_field_n_layers")            \
    F(base_cells,           "terrain_field_base_cells")          \
    F(steps,                "terrain_field_steps")               \
    F(batch_size,           "terrain_field_batch_size")          \
    F(lr,                   "terrain_field_lr")                  \
    F(gradient_weight,      "terrain_field_gradient_weight")     \
    F(seed,                 "terrain_field_seed")                \
    F(device,               "")

RESOLVE_DEFINE_FIELD_REGISTRY(TerrainFieldConfig, RESOLVE_TERRAIN_FIELD_CONFIG_FIELDS)

// Persisted in every coded terrain field (terrain_codec.hpp).
#define RESOLVE_TERRAIN_CODEC_CONFIG_FIELDS(F)       \
    F(max_error, "terrain_codec_max_error")          \
    F(block,     "terrain_codec_block")

RESOLVE_DEFINE_FIELD_REGISTRY(TerrainCodecConfig, RESOLVE_TERRAIN_CODEC_CONFIG_FIELDS)

#define RESOLVE_PRETRAIN_CONFIG_FIELDS(F)  \
    F(mask_ratio,            "")           \
    F(mask_strategy,         "")           \
    F(pretrain_epochs,       "")           \
    F(pretrain_lr,           "")           \
    F(pretrain_weight_decay, "")           \
    F(batch_size,            "")           \
    F(device,                "")           \
    F(log,                   "")           \
    F(seed,                  "")           \
    F(warmup_steps,          "")           \
    F(batch_size_floor,      "")           \
    F(vram_fraction,         "")           \
    F(ema_decay,             "")           \
    F(ema_decay_end,         "")           \
    F(predictor_hidden_dim,  "")           \
    F(predictor_n_layers,    "")           \
    F(predictor_dropout,     "")           \
    F(corruption_rate,       "")           \
    F(temperature,           "")           \
    F(projection_dim,        "")           \
    F(mixup_alpha,           "")

RESOLVE_DEFINE_FIELD_REGISTRY(PretrainConfig, RESOLVE_PRETRAIN_CONFIG_FIELDS)

#define RESOLVE_MLM_PRETRAIN_CONFIG_FIELDS(F) \
    F(mask_prob,             "")              \
    F(pretrain_epochs,       "")              \
    F(pretrain_lr,           "")              \
    F(pretrain_weight_decay, "")              \
    F(batch_size,            "")              \
    F(device,                "")              \
    F(log,                   "")              \
    F(seed,                  "")              \
    F(warmup_steps,          "")              \
    F(batch_size_floor,      "")              \
    F(vram_fraction,         "")

RESOLVE_DEFINE_FIELD_REGISTRY(MLMPretrainConfig, RESOLVE_MLM_PRETRAIN_CONFIG_FIELDS)

#define RESOLVE_VAE_CONFIG_FIELDS(F)       \
    F(latent_dim,            "")           \
    F(encoder_dims,          "")           \
    F(decoder_dims,          "")           \
    F(dropout,               "")           \
    F(kl_weight,             "")           \
    F(kl_anneal_epochs,      "")           \
    F(pretrain_epochs,       "")           \
    F(pretrain_lr,           "")           \
    F(pretrain_weight_decay, "")           \
    F(batch_size,            "")           \
    F(device,                "")           \
    F(log,                   "")           \
    F(seed,                  "")           \
    F(warmup_steps,          "")           \
    F(batch_size_floor,      "")           \
    F(vram_fraction,         "")

RESOLVE_DEFINE_FIELD_REGISTRY(VAEConfig, RESOLVE_VAE_CONFIG_FIELDS)

// The member names of a registered struct, in registry order: the keys a
// value tree or a keyword list may carry for it.
template <typename Cfg>
std::vector<std::string> field_names() {
    std::vector<std::string> names;
    const Cfg cfg{};
    for_each_field(cfg, [&](const char* name, const char*, const auto&) { names.emplace_back(name); });
    return names;
}

// The batch size that actually trained the model, which is config_.batch_size
// after any CUDA auto-halve-on-OOM retry. Not a TrainConfig field (the config
// carries the REQUESTED value under train_batch_size); written and read beside
// the registry pass so a fallback run stays detectable.
inline constexpr const char* kEffectiveBatchSizeKey = "train_effective_batch_size";

// ============================================================================
// Visitor helpers
// ============================================================================

// A row with an empty key is not persisted in the checkpoint.
inline bool has_checkpoint_key(const char* key) noexcept {
    return key != nullptr && key[0] != '\0';
}

// False for the two members Python reaches another way (device, through a
// string property) or not at all (the log callback); the nanobind binder skips
// them.
template <typename T>
inline constexpr bool is_python_bindable_field_v =
    !std::is_same_v<T, torch::Device> && !std::is_same_v<T, LogCallback>;

}  // namespace resolve
