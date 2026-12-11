#pragma once

#include "resolve/suite.hpp"

#include <map>

namespace resolve {

class SuiteOutput {
public:
    SuiteOutput(const std::string& path, SuiteInput& input, const SuiteManifest& manifest,
                const std::vector<std::string>& targets, SuitePredictOptions& options);
    void model(const SuiteTarget& spec, const std::string& encoder, bool presence, const RoleMapping& roles);
    void classify(const SuiteTarget& spec, const SuiteTargetPrediction& prediction,
                  const torch::Tensor& probabilities, const SuiteInput& input,
                  const std::vector<std::string>& plots);
    json::Value tables(const SuitePredictions& predictions, const SuiteInput& input,
                       const SuiteManifest& manifest, const SuitePredictOptions& options,
                       const std::string& directory);

private:
    json::Value schema_, classifications_;
    std::map<std::string, std::string> alliance_codes_;
    std::string id_;
    int level_;
    std::map<std::string, std::vector<std::string>> records_;
    std::map<std::string, std::string> keys_, encoders_;
    std::map<std::string, bool> presence_;
    std::map<std::string, std::vector<std::string>> model_inputs_;
    std::string class_code(const std::string& target, const std::string& raw) const;
    std::string class_name(const std::string& target, const std::string& code) const;
    std::map<std::string, json::Value> fields_;
    std::string uncertainty_;
    std::optional<ColumnTable> dated_header_;
};

}  // namespace resolve
