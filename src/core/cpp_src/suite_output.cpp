#include "resolve/suite_output.hpp"
#include "resolve/enum_names.hpp"
#include "resolve/row_cells.hpp"
#include "resolve/sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <set>

namespace resolve {
namespace {
using Json = json::Value;
using Strings = std::vector<std::string>;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

std::string key(const std::string& name) {
    std::string out;
    for (unsigned char c : name) if (std::isalnum(c)) out += static_cast<char>(std::tolower(c));
    return out;
}

std::string joined(const Strings& strings) {
    std::string out;
    for (const auto& s : strings) {
        if (!out.empty()) out += "|";
        out += s;
    }
    return out;
}

void substitute(std::string& text, const std::string& term, const std::string& value) {
    auto i = text.find(term);
    if (i != std::string::npos) text.replace(i, term.size(), value);
}

std::vector<double> numbers(const torch::Tensor& tensor) {
    if (!tensor.defined() || tensor.numel() == 0) return {};
    auto cpu = tensor.detach().to(torch::kCPU, torch::kFloat64).contiguous();
    return {cpu.data_ptr<double>(), cpu.data_ptr<double>() + cpu.numel()};
}

Json texts(const Strings& strings) {
    auto out = Json::array();
    for (const auto& s : strings) out.push_back(s.empty() ? Json{} : Json(s));
    return out;
}

std::string ancestor(std::string code, int level) {
    if (!level) return code;
    code.erase(std::remove(code.begin(), code.end(), '.'), code.end());
    return code.substr(0, static_cast<size_t>(level));
}

int native_level(const std::string& target) {
    for (int l = 1; l <= 3; ++l) if (target == "eunis_l" + std::to_string(l)) return l;
    return target == "eunis" ? 1 : 0;
}

std::pair<std::string, std::string> survey_date(std::string_view s) {
    auto digits = [](std::string_view x) {
        return !x.empty() && std::all_of(x.begin(), x.end(), [](char c) { return c >= '0' && c <= '9'; });
    };
    if (s.size() >= 4 && digits(s.substr(0, 4))) {
        auto year = std::string(s.substr(0, 4));
        auto month = s.size() > 5 && s[4] == '-' ? s.substr(5, 2) : std::string_view{};
        if (!digits(month) && !month.empty()) month = month.substr(0, 1);
        return {year, digits(month) ? std::string(month) : ""};
    }
    auto first = s.find_first_of("./");
    if (first == s.npos || first > 2 || !digits(s.substr(0, first))) return {};
    auto last = s.find_first_of("./", first + 1);
    if (last == s.npos || last - first > 3) return {};
    auto month = s.substr(first + 1, last - first - 1), year = s.substr(last + 1, 4);
    if (year.size() != 4 || !digits(month) || !digits(year)) return {};
    return {std::string(year), std::string(month)};
}

void add_template(Json& schema, const SuiteTarget& target) {
    const auto kind = enum_to_name(target.combine);
    const auto& templates = schema.at("templates").at(kind);
    const auto unit = key(target.units);
    const auto value = target.name + (unit.empty() ? "" : "_" + unit);
    auto cols = schema.at("columns");
    for (auto col : templates.items()) {
        for (auto& [k, field] : col.members()) {
            auto text = field.as_string();
            substitute(text, "{value}", value);
            substitute(text, "{target}", target.name);
            substitute(text, "{unit}", target.units);
            field = text;
        }
        cols.push_back(std::move(col));
    }
    schema.set("columns", std::move(cols));
}
}  // namespace

SuiteOutput::SuiteOutput(const std::string& path, SuiteInput& input, const SuiteManifest& manifest,
                         const Strings& loaded, SuitePredictOptions& options)
    : schema_(json::read_file(path)), id_(options.columns.plot_id.value_or(manifest.inputs.plot_id)),
      level_(options.classification_level) {
    if (level_ < 0 || level_ > 3) throw std::invalid_argument("classification_level must be 1, 2 or 3");
    classifications_ = json::read_file((std::filesystem::path(path).parent_path() / "classifications.json").string());
    for (const auto& [code, names] : classifications_.at("alliance").members()) {
        alliance_codes_[code] = code;
        for (const auto& name : names.items()) if (!name.as_string().empty()) alliance_codes_[name.as_string()] = code;
    }
    const auto header = input.plot_source().open();
    std::map<std::string, std::string> names;
    for (const auto& name : header->columns()) names.try_emplace(key(name), name);
    for (const auto& [target, axes] : schema_.at("inputs").members()) {
        Strings mapped;
        for (const auto& axis : axes.items()) {
            for (const auto& alias : axis.items()) {
                auto i = names.find(key(alias.as_string()));
                if (i != names.end()) { mapped.push_back(i->second); break; }
            }
        }
        if (mapped.size() == axes.size()) records_[target] = std::move(mapped);
    }
    if (records_.contains("date") && (!records_.contains("year") || !names.contains("month"))) {
        Strings columns = header->columns();
        std::vector<Strings> cells(columns.size());
        Strings years, months;
        const int date = header->column_index(records_.at("date").front());
        const int id = require_column(*header, id_, "plot ID", "survey dates");
        std::set<std::string> seen;
        header->read_rows([&](size_t, RowFields row) {
            if (!input.has_header() && !seen.insert(std::string(cell_at(row, id).value_or(""))).second) return;
            for (size_t j = 0; j < cells.size(); ++j) cells[j].emplace_back(cell_at(row, static_cast<int>(j)).value_or(""));
            auto [year, month] = survey_date(cell_at(row, date).value_or(""));
            years.push_back(year);
            months.push_back(month);
        });
        if (!records_.contains("year")) {
            columns.push_back("Year");
            cells.push_back(std::move(years));
            records_["year"] = {"Year"};
        }
        if (!names.contains("month")) {
            columns.push_back("Month");
            cells.push_back(std::move(months));
        }
        dated_header_.emplace(std::move(columns), std::move(cells));
        input = input.with_header(*dated_header_);
    }
    if (options.columns.latitude && options.columns.longitude) {
        records_["location"] = {*options.columns.latitude, *options.columns.longitude};
    } else if (manifest.inputs.reads_coordinates()) {
        records_["location"] = {manifest.inputs.latitude, manifest.inputs.longitude};
    }
    if (options.columns.survey_year) records_["year"] = {*options.columns.survey_year};
    if (records_.contains("uncertainty")) uncertainty_ = records_.at("uncertainty").front();
    uncertainty_ = options.columns.terrain.uncertainty.value_or(uncertainty_);
    if (options.gap_fitting && records_.contains("year") && !options.columns.survey_year)
        options.columns.survey_year = records_.at("year")[0];
    std::map<std::string, Strings> explicit_records;
    for (const auto& [name, cols] : options.columns.recorded) {
        if (std::find(loaded.begin(), loaded.end(), name) == loaded.end() || explicit_records.contains(name))
            throw std::invalid_argument("recorded values: unknown or repeated loaded target '" + name + "'");
        explicit_records[name] = cols;
    }
    options.columns.recorded.clear();
    bool has_habitat = false;
    for (const auto& name : loaded) {
        const auto& spec = manifest.target(name);
        const bool habitat = name == "eunis_finest" || native_level(name);
        has_habitat |= habitat;
        const auto at = level_ ? level_ : native_level(name) ? native_level(name) : 3;
        const auto target = habitat ? "eunis_l" + std::to_string(at) : name;
        keys_[name] = target;
        if (explicit_records.contains(name)) records_[target] = explicit_records.at(name);
        else if (habitat && records_.contains("eunis")) records_[target] = records_.at("eunis");
        if (auto i = records_.find(target); i != records_.end()) {
            const size_t width = spec.combine == SuiteCombine::SphericalMean ? 2 : 1;
            if (i->second.size() != width) throw std::invalid_argument("recorded values: wrong number of columns for " + name);
            if (spec.combine != SuiteCombine::Vote) options.columns.recorded.emplace_back(name, i->second);
        }
        const auto& cols = schema_.at("columns").items();
        if (std::none_of(cols.begin(), cols.end(), [&](const Json& c) { return c.at("target").as_string() == target; }))
            add_template(schema_, spec);
    }
    if (!has_habitat && records_.contains("eunis"))
        records_["eunis_l" + std::to_string(level_ ? level_ : 3)] = records_.at("eunis");
}

void SuiteOutput::model(const SuiteTarget& spec, const std::string& encoder, bool presence, const RoleMapping& roles) {
    auto& reads = model_inputs_[spec.name];
    reads.push_back(roles.species_id);
    if (!presence && roles.abundance) reads.push_back(*roles.abundance);
    for (const auto& role : {roles.genus, roles.family, roles.latitude, roles.longitude})
        if (role) reads.push_back(*role);
    reads.insert(reads.end(), roles.covariates.begin(), roles.covariates.end());
    reads.insert(reads.end(), roles.categoricals.begin(), roles.categoricals.end());
    encoders_[spec.name] = encoder;
    presence_[spec.name] = presence;
}

std::string SuiteOutput::class_code(const std::string& target, const std::string& raw) const {
    if (target == "alliance") {
        if (auto i = alliance_codes_.find(raw); i != alliance_codes_.end()) return i->second;
        if (raw.size() > 5 && alliance_codes_.contains(raw.substr(0, 5)) &&
            (std::isdigit(static_cast<unsigned char>(raw[5])) || raw[5] == '.' || raw[5] == '-'))
            return raw.substr(0, 5);
    }
    const int level = native_level(target);
    if (level) {
        const auto& ancestors = classifications_.at("eunis").at(std::to_string(level)).at("ancestors");
        if (ancestors.contains(raw)) return ancestors.at(raw).as_string();
    }
    return ancestor(raw, level);
}

std::string SuiteOutput::class_name(const std::string& target, const std::string& code) const {
    if (target == "alliance") {
        const auto& units = classifications_.at("alliance");
        if (units.contains(code)) return units.at(code).items()[0].as_string();
    }
    if (int level = native_level(target)) {
        const auto& names = classifications_.at("eunis").at(std::to_string(level)).at("names");
        if (names.contains(code)) return names.at(code).as_string();
    }
    return {};
}

void SuiteOutput::classify(const SuiteTarget& spec, const SuiteTargetPrediction& prediction,
                          const torch::Tensor& probabilities, const SuiteInput& input, const Strings& plots) {
    const auto& target = keys_.at(spec.name);
    const int level = native_level(target);
    const bool alliance = target == "alliance";
    const auto& units = classifications_.at("alliance");
    auto observed = records_.contains(target) ? input.plot_text(id_, records_.at(target).front(), plots) : Strings(plots.size());
    const auto& fine = prediction.class_names;
    Strings classes;
    std::vector<size_t> coarse;
    for (const auto& code : fine) {
        auto parent = class_code(target, code);
        if (level && parent.size() < static_cast<size_t>(level)) { coarse.push_back(SIZE_MAX); continue; }
        auto it = std::find(classes.begin(), classes.end(), parent);
        coarse.push_back(it - classes.begin());
        if (it == classes.end()) classes.push_back(std::move(parent));
    }
    const auto probs = numbers(probabilities), eligible = numbers(prediction.imputed);
    const auto members = probabilities.size(0);
    Strings values, origins, names;
    std::vector<double> agreements, probabilities_shown;
    const auto* labels = spec.training.find("class_names");
    for (size_t p = 0; p < plots.size(); ++p) {
        auto record = class_code(target, observed[p]);
        const bool parent = !record.empty() && (level ? record.size() < static_cast<size_t>(level) :
            alliance ? units.contains(record) && record.size() < 5 :
            std::find(classes.begin(), classes.end(), record) == classes.end() &&
            std::any_of(classes.begin(), classes.end(), [&](const auto& c) { return c.starts_with(record); }));
        bool valid = eligible[p] && !classes.empty();
        std::vector<double> votes(classes.size()), mean(classes.size());
        for (int64_t m = 0; valid && m < members; ++m) {
            std::vector<double> sums(classes.size());
            double mass = 0;
            for (size_t f = 0; f < fine.size(); ++f) {
                size_t c = coarse[f];
                if (c == SIZE_MAX || (parent && !classes[c].starts_with(record))) continue;
                auto v = probs[(m * plots.size() + p) * fine.size() + f];
                sums[c] += v;
                mass += v;
            }
            if (!(mass > 0)) { valid = false; break; }
            votes[std::max_element(sums.begin(), sums.end()) - sums.begin()]++;
            for (size_t c = 0; c < sums.size(); ++c) mean[c] += sums[c] / (members * (parent ? mass : 1.0));
        }
        const bool recorded = !record.empty() && !parent;
        std::string shown = recorded ? record : "";
        if (!recorded && valid) {
            size_t best = 0;
            for (size_t c = 1; c < classes.size(); ++c)
                if (votes[c] > votes[best] || (votes[c] == votes[best] && mean[c] > mean[best])) best = c;
            shown = classes[best];
        }
        const auto it = std::find(classes.begin(), classes.end(), shown);
        const size_t i = it - classes.begin();
        values.push_back(shown);
        origins.push_back(recorded ? "recorded" : shown.empty() ? "missing" : "imputed");
        auto name = class_name(target, shown);
        if (name.empty() && labels && labels->contains(shown)) name = labels->at(shown).as_string();
        names.push_back(std::move(name));
        agreements.push_back(valid && i < classes.size() ? votes[i] / members : missing);
        probabilities_shown.push_back(valid && i < classes.size() ? mean[i] : missing);
    }
    auto& out = fields_[target] = Json::object();
    out.set("value", texts(values));
    out.set("name", texts(names));
    out.set("source", texts(origins));
    out.set("agreement", Json::array_of(agreements));
    out.set("probability", Json::array_of(probabilities_shown));
}


namespace {
Json numeric_fields(const std::vector<std::vector<double>>& recorded, const SuiteTargetPrediction* model,
                    const Strings& axes, const std::vector<double>& uncertainty) {
    auto out = Json::object();
    const auto width = axes.size(), n = recorded.front().size();
    auto raw = model ? numbers(model->value) : std::vector<double>{};
    auto fitted = model && model->gap_fit ? numbers(model->gap_fit->fitted) : raw;
    auto method = model && model->gap_fit ? numbers(model->gap_fit->method) : std::vector<double>{};
    Strings sources(n), methods(n);
    auto radius = uncertainty;
    std::vector<std::vector<double>> values(width, std::vector<double>(n, missing)), predictions = values;
    for (size_t p = 0; p < n; ++p) {
        bool known = true, available = model != nullptr;
        for (size_t j = 0; j < width; ++j) {
            known &= std::isfinite(recorded[j][p]);
            if (model) {
                predictions[j][p] = raw[p * width + j];
                available &= std::isfinite(raw[p * width + j]) && std::isfinite(fitted[p * width + j]);
            }
        }
        sources[p] = known ? "recorded" : available ? "imputed" : "missing";
        if (!known && available) methods[p] = method.empty() ? "resolve" : gap_method_label(static_cast<int64_t>(method[p]));
        for (size_t j = 0; j < width; ++j) {
            if (known) values[j][p] = recorded[j][p];
            else if (available) values[j][p] = fitted[p * width + j];
        }
        if (!radius.empty() && (!known || radius[p] < 0)) radius[p] = missing;
    }
    out.set("source", texts(sources));
    out.set("method", texts(methods));
    for (size_t j = 0; j < width; ++j) {
        out.set(axes[j], Json::array_of(values[j]));
        if (model) out.set(width == 1 ? "model" : axes[j]+"_model", Json::array_of(predictions[j]));
    }
    if (model) out.set("spread", Json::array_of(numbers(model->dispersion)));
    if (!radius.empty()) out.set("uncertainty", Json::array_of(radius));
    if (model && model->terrain) {
        const auto& terrain = *model->terrain;
        out.set("terrain", Json::array_of(numbers(torch::where(terrain.result.applied, terrain.result.corrected, missing))));
        out.set("dem", Json::array_of(numbers(terrain.dem)));
        out.set("dem_1km", Json::array_of(numbers(terrain.dem_1km)));
    }
    return out;
}

void fitted_rows(Json& rows, const Json& base, const GapFitReport& report, const GapFittingConfig& config,
                 const std::string& unit, const Json& descriptions) {
    for (const auto& group : report.groups) {
        auto row = base;
        auto code = enum_to_name(group.method);
        row.set("gap_group", group.group);
        row.set("fit_status", "fitted");
        row.set("selection", config.candidates.size() == 1 || !config.fixed_method(report.target, group.group).empty() ? "user" : "automatic");
        row.set("selected_method", code);
        row.set("method_description", descriptions.at(code));
        for (const auto& [kind, k] : group.k) row.set(kind + "_k", k);
        row.set("n_complete", group.n_complete);
        row.set("n_gaps", group.n_gaps);
        row.set("n_scored", group.n_estimated);
        row.set("n_folds", report.folds.n_folds);
        const bool position = report.scale == GapScale::Geographic;
        row.set("error_metric", position ? "median_great_circle_distance" : "mean_absolute_error");
        row.set("error_unit", position ? "km" : report.scale == GapScale::Log ? "log1p" : unit);
        for (const auto& [method, cv] : group.cv_error) {
            if (method == group.method) row.set("selected_method_cv_error", cv);
        }
        row.set("raw_model_cv_error", group.raw_model_cv_error);
        row.set("procedure_cv_error", group.estimated_error);
        rows.push_back(std::move(row));
    }
}
}  // namespace

json::Value SuiteOutput::tables(const SuitePredictions& predictions, const SuiteInput& input,
                                const SuiteManifest& manifest, const SuitePredictOptions& options,
                                const std::string& directory) {
    const auto& ids = predictions.plot_ids;
    const auto n = ids.size();
    auto global = Json::object(), methods = Json::array();
    global.set("id", Json::array_of(ids));
    std::vector<Strings> ineligible(n);
    std::map<std::string, const SuiteTargetPrediction*> targets;
    for (const auto& t : predictions.targets) {
        auto k = keys_.at(t.name);
        targets[k] = &t;
        auto mask = numbers(t.imputed);
        for (size_t p = 0; p < n; ++p) if (!mask[p]) ineligible[p].push_back(k);
        if (!global.contains("share")) {
            const auto& r = t.recognition;
            global.set("share", Json::array_of(numbers(presence_.at(t.name) ? r.count_share : r.abundance_share)));
        }
    }
    if (!targets.empty()) {
        Strings eligible;
        for (const auto& absent : ineligible) {
            std::string text;
            for (const auto& name : absent) text += (text.empty() ? "" : ", ") + name;
            eligible.push_back(absent.empty() ? "yes" : absent.size() == targets.size() ? "no" : "no: " + text);
        }
        global.set("eligible", texts(eligible));
    }
    fields_["_"] = std::move(global);
    const auto release = sha256_file((std::filesystem::path(directory) / "manifest.json").string());
    std::set<std::string> seen;
    for (const auto& col : schema_.at("columns").items()) {
        auto k = col.at("target").as_string();
        if (k == "_" || !seen.insert(k).second) continue;
        const auto* t = targets.contains(k) ? targets.at(k) : nullptr;
        if (!t && !records_.contains(k)) continue;
        const int level = native_level(k);
        bool vote = t ? t->combine == SuiteCombine::Vote : level || k == "alliance";
        if (!t && vote) {
            Strings values, names;
            for (const auto& raw : input.plot_text(id_, records_.at(k).front(), ids)) {
                auto code = class_code(k, raw);
                if (code.empty() || (level && code.size() < static_cast<size_t>(level)) ||
                    (k == "alliance" && alliance_codes_.contains(code) && code.size() < 5)) break;
                names.push_back(class_name(k, code));
                values.push_back(std::move(code));
            }
            if (values.size() != n) continue;
            auto& field = fields_[k] = Json::object();
            field.set("value", texts(values));
            field.set("name", texts(names));
            field.set("source", texts(Strings(n, "recorded")));
        }
        if (!vote) {
            bool position = t ? t->combine == SuiteCombine::SphericalMean : k == "location";
            Strings axes = position ? Strings{"latitude", "longitude"} : Strings{"value"};
            std::vector<std::vector<double>> observed(axes.size(), std::vector<double>(n, missing));
            if (records_.contains(k)) observed = input.plot_columns(id_, records_.at(k), ids, "recorded values");
            if (!t && std::any_of(observed.begin(), observed.end(), [](const auto& axis) {
                return std::any_of(axis.begin(), axis.end(), [](double v) { return !std::isfinite(v); });
            })) continue;
            std::vector<double> uncertainty;
            if (position && !uncertainty_.empty()) uncertainty = input.plot_columns(id_, {uncertainty_}, ids, "location uncertainty").front();
            fields_[k] = numeric_fields(observed, t, axes, uncertainty);
        }
        auto row = Json::object();
        for (const auto& name : schema_.at("method_fields").items()) row.set(name.as_string(), nullptr);
        for (const auto& field : schema_.at("columns").items()) {
            if (field.at("target").as_string() == k && field.at("role").as_string() == "source") {
                const auto& name = field.at("name").as_string();
                row.set("variable", name.substr(0, name.size() - std::string("_source").size()));
                break;
            }
        }
        if (level) row.set("classification_level", level);
        row.set("gap_group", "all");
        row.set("selection", "automatic");
        const auto& sources = fields_.at(k).at("source").items();
        const int64_t recorded = std::count_if(sources.begin(), sources.end(), [](const Json& s) { return s.as_string() == "recorded"; });
        row.set("n_complete", recorded);
        row.set("n_gaps", static_cast<int64_t>(n) - recorded);
        row.set("fit_status", "fully recorded");
        if (t) {
            const auto& spec = manifest.target(t->name);
            Strings files;
            for (const auto& member : spec.members) files.push_back(member.file);
            row.set("model_release", release);
            row.set("suite", manifest.name);
            row.set("encoder", encoders_.at(t->name));
            row.set("member_ids", joined(files));
            row.set("model_inputs", joined(model_inputs_.at(t->name)));
            if (t->gap_fit) {
                const auto& report = t->gap_fit->report;
                if (!report.groups.empty()) {
                    fitted_rows(methods, row, report, *options.gap_fitting, t->units, schema_.at("methods"));
                    continue;
                }
                row.set("fit_status", report.skipped.empty() ? "no eligible gaps" : report.skipped);
                row.set("n_complete", report.n_complete);
                row.set("n_gaps", report.n_gaps);
            } else row.set("fit_status", vote ? "classification" : options.gap_fitting ? "no recorded values" : "off");
            if (!vote && static_cast<size_t>(recorded) < n) {
                row.set("selected_method", "resolve");
                row.set("method_description", schema_.at("methods").at("resolve"));
            }
        }
        methods.push_back(std::move(row));
    }
    auto plots = Json::object(), dictionary = Json::array();
    for (const auto* group : {"id", "value", "provenance", "diagnostic"}) {
        for (const auto& col : schema_.at("columns").items()) {
            if (col.at("group").as_string() != group) continue;
            auto i = fields_.find(col.at("target").as_string());
            if (i == fields_.end()) continue;
            const auto* values = i->second.find(col.at("role").as_string());
            if (!values) continue;
            plots.set(col.at("name").as_string(), *values);
            auto entry = Json::object();
            for (const auto& key : schema_.at("dictionary_fields").items()) entry.set(key.as_string(), col.at(key.as_string()));
            dictionary.push_back(std::move(entry));
        }
    }
    auto out = Json::object();
    out.set("plots", std::move(plots));
    out.set("columns", std::move(dictionary));
    out.set("methods", std::move(methods));
    return out;
}

}  // namespace resolve
