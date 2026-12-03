// T2A: raw next-token scoring, no sampler or token biases.
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

static std::string unhex(const std::string & s) {
    if (s.size()%2) throw std::runtime_error("odd hex length");
    std::string r;
    for (size_t i=0;i<s.size();i+=2) r.push_back(char(std::stoi(s.substr(i,2),nullptr,16)));
    return r;
}
static std::vector<llama_token> tokenize(const llama_vocab * v,const std::string & s) {
    std::vector<llama_token> r(s.size()+16);
    int n=llama_tokenize(v,s.data(),int32_t(s.size()),r.data(),int32_t(r.size()),false,false);
    if(n<0) {
        r.resize(-n);
        n=llama_tokenize(v,s.data(),int32_t(s.size()),r.data(),int32_t(r.size()),false,false);
    }
    if(n<=0) throw std::runtime_error("tokenization failed");
    r.resize(n);
    return r;
}
struct Record {
    std::array<llama_token,4> choices;
    std::array<float,4> logits;
    llama_token top;
    int count;
    std::vector<float> full_logits;
    std::vector<llama_token> prompt_ids;
};
static Record score(llama_context * ctx,const llama_vocab * vocab,const std::string & prompt) {
    auto ids=tokenize(vocab,prompt);
    if(ids.size()>512) throw std::runtime_error("context overflow");
    Record r{};
    r.count=int(ids.size());
    r.prompt_ids=ids;
    for(int i=0;i<4;i++) {
        auto full=tokenize(vocab,prompt+" "+char('A'+i));
        if(full.size()!=ids.size()+1 || !std::equal(ids.begin(),ids.end(),full.begin()))
            throw std::runtime_error("unstable answer boundary");
        r.choices[i]=full.back();
        for(int j=0;j<i;j++) if(r.choices[i]==r.choices[j]) throw std::runtime_error("duplicate choice");
    }
    llama_memory_clear(llama_get_memory(ctx),true);
    if(llama_decode(ctx,llama_batch_get_one(ids.data(),int32_t(ids.size())))!=0)
        throw std::runtime_error("decode failed");
    const float * z=llama_get_logits_ith(ctx,-1);
    if(!z) throw std::runtime_error("missing logits");
    const int n=llama_vocab_n_tokens(vocab);
    if(n<=0) throw std::runtime_error("invalid vocabulary");
    r.top=0;
    for(int i=0;i<n;i++) {
        if(!std::isfinite(z[i])) throw std::runtime_error("nonfinite logits");
        if(z[i]>z[r.top]) r.top=i;
    }
    r.full_logits.assign(z,z+n);
    for(int i=0;i<4;i++) r.logits[i]=z[r.choices[i]];
    return r;
}
static bool same(const Record & a,const Record & b) {
    return a.choices==b.choices && a.logits==b.logits && a.top==b.top && a.count==b.count && a.prompt_ids==b.prompt_ids && a.full_logits.size()==b.full_logits.size() &&
           std::memcmp(a.full_logits.data(),b.full_logits.data(),a.full_logits.size()*sizeof(float))==0;
}
int main(int argc,char ** argv) {
    try {
        if(argc!=4) throw std::runtime_error("usage: score_mimo MODEL prompts.hex output.tsv");
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model) throw std::runtime_error("model load failed");
        auto cp=llama_context_default_params();
        cp.n_ctx=512; cp.n_batch=512; cp.n_ubatch=512; cp.n_threads=4; cp.n_threads_batch=4;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx) throw std::runtime_error("context failed");
        const auto * vocab=llama_model_get_vocab(model.get());
        std::ifstream in(argv[2]);
        std::ofstream out(argv[3]);
        if(!in || !out) throw std::runtime_error("file open failed");
        out<<std::setprecision(std::numeric_limits<float>::max_digits10);
        std::vector<std::string> prompts;
        std::vector<Record> records;
        std::string line;
        while(std::getline(in,line)) {
            prompts.push_back(unhex(line));
            auto r=score(ctx.get(),vocab,prompts.back());
            out<<records.size()<<'\t'<<r.count<<'\t'<<r.top;
            for(auto id:r.choices) out<<'\t'<<id;
            for(auto x:r.logits) out<<'\t'<<x;
            out<<'\n'; out.flush();
            // Keep full logits only for the two prospectively selected repeat checks.
            if(!records.empty() && records.size()!=223) r.full_logits.clear();
            records.push_back(std::move(r));
            if(records.size()%16==0) std::cerr<<"MIMO_SCORED "<<records.size()<<"\n";
        }
        if(records.size()!=224) throw std::runtime_error("incorrect denominator");
        for(size_t i:{size_t(0),records.size()-1}) {
            if(!same(records[i],score(ctx.get(),vocab,prompts[i]))) throw std::runtime_error("repeated prompt parity failed");
        }
        std::cerr<<"MIMO_REPEAT_PARITY 2/2\n";
        if(!out) throw std::runtime_error("output write failed");
        return 0;
    } catch(const std::exception & e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
