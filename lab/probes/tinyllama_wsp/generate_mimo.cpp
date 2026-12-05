// T2R: native chat prompt, bounded greedy generation; no label or external tool input.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int BUDGET=192;
constexpr int CONTEXT=512;

static std::string unhex(const std::string & s) {
    if(s.size()%2) throw std::runtime_error("odd hex length");
    std::string r;
    for(size_t i=0;i<s.size();i+=2) r.push_back(char(std::stoi(s.substr(i,2),nullptr,16)));
    return r;
}
static std::vector<llama_token> tokenize(const llama_vocab * v,const std::string & s) {
    std::vector<llama_token> r(s.size()+16);
    int n=llama_tokenize(v,s.data(),int32_t(s.size()),r.data(),int32_t(r.size()),false,true);
    if(n<0) {
        r.resize(-n);
        n=llama_tokenize(v,s.data(),int32_t(s.size()),r.data(),int32_t(r.size()),false,true);
    }
    if(n<=0) throw std::runtime_error("tokenization failed");
    r.resize(n);
    return r;
}
static llama_token greedy(llama_context * ctx,const llama_vocab * v) {
    const float * logits=llama_get_logits_ith(ctx,-1);
    const int n=llama_vocab_n_tokens(v);
    if(!logits || n<=0) throw std::runtime_error("invalid logits");
    llama_token top=0;
    for(int i=0;i<n;++i) {
        if(!std::isfinite(logits[i])) throw std::runtime_error("nonfinite logits");
        if(logits[i]>logits[top]) top=i;
    }
    return top;
}
int main(int argc,char ** argv) {
    try {
        if(argc!=4) throw std::runtime_error("usage: generate_mimo MODEL prompts.tsv outputs.tsv");
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model) throw std::runtime_error("model load failed");
        auto cp=llama_context_default_params();
        cp.n_ctx=CONTEXT; cp.n_batch=CONTEXT; cp.n_ubatch=CONTEXT;
        cp.n_threads=4; cp.n_threads_batch=4;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx) throw std::runtime_error("context load failed");
        const auto * vocab=llama_model_get_vocab(model.get());
        std::ifstream in(argv[2]);
        std::ofstream out(argv[3]);
        if(!in || !out) throw std::runtime_error("file open failed");
        std::string line;
        int index=0;
        while(std::getline(in,line)) {
            const size_t tab=line.find('\t');
            if(tab==std::string::npos) throw std::runtime_error("bad input schema");
            auto ids=tokenize(vocab,unhex(line.substr(0,tab)));
            std::istringstream stream(line.substr(tab+1));
            std::vector<llama_token> expected;
            llama_token id;
            while(stream>>id) expected.push_back(id);
            if(!stream.eof() || expected!=ids) throw std::runtime_error("official tokenizer parity failure");
            if(ids.size()+BUDGET>CONTEXT) throw std::runtime_error("context overflow");
            llama_memory_clear(llama_get_memory(ctx.get()),true);
            if(llama_decode(ctx.get(),llama_batch_get_one(ids.data(),int32_t(ids.size())))!=0)
                throw std::runtime_error("prompt decode failed");
            std::vector<llama_token> generated;
            bool eog=false;
            for(int j=0;j<BUDGET;++j) {
                llama_token next=greedy(ctx.get(),vocab);
                generated.push_back(next);
                if(llama_vocab_is_eog(vocab,next)) { eog=true; break; }
                if(j+1<BUDGET && llama_decode(ctx.get(),llama_batch_get_one(&next,1))!=0)
                    throw std::runtime_error("generation decode failed");
            }
            out<<index<<'\t'<<ids.size()<<'\t'<<(eog?"eog":"cap")<<'\t';
            for(size_t j=0;j<generated.size();++j) {
                if(j) out<<' ';
                out<<generated[j];
            }
            out<<'\n'; out.flush();
            if(!out) throw std::runtime_error("write failed");
            ++index;
            std::cerr<<"MIMO_REASONED "<<index<<"/64 tokens="<<generated.size()<<"\n";
        }
        if(index!=64) throw std::runtime_error("unexpected denominator");
        return 0;
    } catch(const std::exception & e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
