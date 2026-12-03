// T2A: raw next-token scoring, no sampler or token biases.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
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
struct Capture {
    int width=0;
    int tokens=0;
    int visits=0;
    bool valid=true;
    std::vector<float> last;
    void reset(int n) {
        tokens=n; visits=0; valid=true;
        last.assign(width,0.f);
    }
};
static bool capture_eval(ggml_tensor * t,bool ask,void * user) noexcept {
    auto & c=*static_cast<Capture *>(user);
    const bool match=std::strcmp(t->name,"l_out-20")==0;
    if(ask) return match;
    if(!match) return true;
    ++c.visits;
    const size_t row=size_t(c.width)*sizeof(float);
    if(c.visits!=1 || c.tokens<=0 || c.width<=0 || t->type!=GGML_TYPE_F32 ||
       t->ne[0]!=c.width || t->ne[1]!=c.tokens || t->ne[2]!=1 || t->ne[3]!=1 ||
       t->nb[0]!=sizeof(float) || t->nb[1]!=row) {
        c.valid=false;
        return false;
    }
    ggml_backend_tensor_get(t,c.last.data(),size_t(c.tokens-1)*row,row);
    for(float x:c.last) if(!std::isfinite(x)) { c.valid=false; return false; }
    return true;
}
struct Record {
    std::array<llama_token,4> choices;
    std::array<float,4> logits;
    llama_token top;
    int count;
    std::vector<float> full_logits;
    std::vector<llama_token> prompt_ids;
    std::vector<float> residual;
};
static Record score(llama_context * ctx,const llama_vocab * vocab,const std::string & prompt,Capture * capture=nullptr) {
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
    if(capture) capture->reset(r.count);
    llama_memory_clear(llama_get_memory(ctx),true);
    if(llama_decode(ctx,llama_batch_get_one(ids.data(),int32_t(ids.size())))!=0)
        throw std::runtime_error("decode failed");
    if(capture) {
        if(!capture->valid || capture->visits!=1) throw std::runtime_error("residual capture schema/visit failed");
        r.residual=capture->last;
    }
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
        if(argc!=4 && argc!=5) throw std::runtime_error("usage: score_mimo MODEL prompts.hex output.tsv [capture.tsv]");
        const bool capture_on=argc==5;
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model) throw std::runtime_error("model load failed");
        auto cp=llama_context_default_params();
        cp.n_ctx=512; cp.n_batch=512; cp.n_ubatch=512; cp.n_threads=4; cp.n_threads_batch=4;
        Capture capture;
        if(capture_on) {
            if(llama_model_n_layer(model.get())!=32) throw std::runtime_error("unexpected donor depth");
            capture.width=llama_model_n_embd(model.get());
            if(capture.width<=0) throw std::runtime_error("invalid donor width");
            cp.cb_eval=capture_eval;
            cp.cb_eval_user_data=&capture;
        }
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx) throw std::runtime_error("context failed");
        const auto * vocab=llama_model_get_vocab(model.get());
        std::ifstream in(argv[2]);
        std::ofstream out(argv[3]);
        if(!in || !out) throw std::runtime_error("file open failed");
        out<<std::setprecision(std::numeric_limits<float>::max_digits10);
        std::ofstream features;
        if(capture_on) {
            features.open(argv[4]);
            if(!features) throw std::runtime_error("capture file open failed");
            features<<std::setprecision(std::numeric_limits<float>::max_digits10);
        }
        std::vector<std::string> prompts;
        std::vector<Record> records;
        std::string line;
        while(std::getline(in,line)) {
            prompts.push_back(unhex(line));
            auto r=score(ctx.get(),vocab,prompts.back(),capture_on?&capture:nullptr);
            if(capture_on) {
                features<<records.size();
                for(float x:r.residual) features<<'\t'<<x;
                features<<'\n';
            }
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
            auto repeat=score(ctx.get(),vocab,prompts[i],capture_on?&capture:nullptr);
            if(!same(records[i],repeat)) throw std::runtime_error("repeated prompt parity failed");
            if(capture_on && (records[i].residual.size()!=repeat.residual.size() ||
               std::memcmp(records[i].residual.data(),repeat.residual.data(),repeat.residual.size()*sizeof(float))!=0))
                throw std::runtime_error("repeated residual parity failed");
        }
        if(capture_on) {
            // Destroy the capture context before creating the independent no-hook control.
            ctx.reset();
            cp.cb_eval=nullptr; cp.cb_eval_user_data=nullptr;
            ctx.reset(llama_init_from_model(model.get(),cp));
            if(!ctx) throw std::runtime_error("control context failed");
            for(size_t i:{size_t(0),records.size()-1})
                if(!same(records[i],score(ctx.get(),vocab,prompts[i])))
                    throw std::runtime_error("capture/no-capture full-logit parity failed");
            features.flush();
            if(!features) throw std::runtime_error("capture output failed");
            std::cerr<<"MIMO_CAPTURE_PARITY 2/2; width "<<capture.width<<"\n";
        }
        std::cerr<<"MIMO_REPEAT_PARITY 2/2\n";
        if(!out) throw std::runtime_error("output write failed");
        return 0;
    } catch(const std::exception & e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
