// T3A: observe l_out-20 at a specified archived trace endpoint, without writing weights.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Capture {
    int width=0, tokens=0, visits=0;
    bool active=false, valid=true;
    std::vector<float> last;
    void arm(int n) {
        tokens=n; visits=0; active=true; valid=true;
        last.assign(width,0.f);
    }
};
static bool observe(ggml_tensor * t,bool ask,void * user) noexcept {
    auto & c=*static_cast<Capture *>(user);
    const bool match=c.active && std::strcmp(t->name,"l_out-20")==0;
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
struct Request {
    std::string id;
    int prefill;
    llama_token expected;
    std::vector<llama_token> ids;
};
struct Result {
    llama_token next;
    std::vector<float> logits,residual;
};
static Request parse(const std::string & line,int n_vocab) {
    Request r{};
    std::istringstream s(line);
    if(!(s>>r.id>>r.prefill>>r.expected)) throw std::runtime_error("request header");
    llama_token id;
    while(s>>id) r.ids.push_back(id);
    if(!s.eof() || r.prefill<=0 || size_t(r.prefill)>r.ids.size() || r.ids.size()>=512 ||
       r.expected<0 || r.expected>=n_vocab ||
       std::any_of(r.ids.begin(),r.ids.end(),[&](llama_token i){return i<0 || i>=n_vocab;}))
        throw std::runtime_error("request schema");
    return r;
}
static Result replay(llama_context * ctx,const Request & r,int n_vocab,Capture * c,bool strict) {
    auto ids=r.ids;
    llama_memory_clear(llama_get_memory(ctx),true);
    if(c) {
        c->active=false;
        if(size_t(r.prefill)==ids.size()) c->arm(r.prefill);
    }
    if(llama_decode(ctx,llama_batch_get_one(ids.data(),r.prefill))!=0)
        throw std::runtime_error("prefill decode");
    for(size_t j=r.prefill;j<ids.size();++j) {
        if(c && j+1==ids.size()) c->arm(1);
        if(llama_decode(ctx,llama_batch_get_one(ids.data()+j,1))!=0)
            throw std::runtime_error("incremental decode");
    }
    Result result{};
    if(c) {
        c->active=false;
        if(!c->valid || c->visits!=1) throw std::runtime_error("residual schema/visit");
        result.residual=c->last;
    }
    const float * z=llama_get_logits_ith(ctx,-1);
    if(!z) throw std::runtime_error("missing logits");
    result.logits.assign(z,z+n_vocab);
    result.next=0;
    for(int i=0;i<n_vocab;++i) {
        if(!std::isfinite(z[i])) throw std::runtime_error("nonfinite logits");
        if(z[i]>z[result.next]) result.next=i;
    }
    if(strict && result.next!=r.expected) {
        std::cerr<<"TRACE_GREEDY_MISMATCH "<<r.id<<" expected "<<r.expected<<" got "<<result.next<<"\n";
        throw std::runtime_error("archived next-token parity");
    }
    return result;
}
static bool exact(const std::vector<float> & a,const std::vector<float> & b) {
    return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0;
}
int main(int argc,char ** argv) {
    try {
        if(argc!=4 && argc!=5) throw std::runtime_error("usage: capture_trace MODEL requests.tsv residuals.tsv [anchors|copy_sequence]");
        const bool anchors=argc==5 && std::string(argv[4])=="anchors";
        const bool copy_sequence=argc==5 && std::string(argv[4])=="copy_sequence";
        if(argc==5 && !anchors && !copy_sequence) throw std::runtime_error("invalid mode");
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model || llama_model_n_layer(model.get())!=32) throw std::runtime_error("model depth");
        const int n_vocab=llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        Capture capture;
        capture.width=llama_model_n_embd(model.get());
        if(n_vocab<=0 || capture.width<=0) throw std::runtime_error("model dimensions");
        auto cp=llama_context_default_params();
        cp.n_ctx=512; cp.n_batch=512; cp.n_ubatch=512; cp.n_threads=4; cp.n_threads_batch=4;
        cp.cb_eval=observe; cp.cb_eval_user_data=&capture;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx) throw std::runtime_error("capture context");
        std::ifstream in(argv[2]);
        std::ofstream out(argv[3]);
        if(!in || !out) throw std::runtime_error("file open");
        std::vector<Request> requests;
        std::string line;
        while(std::getline(in,line)) requests.push_back(parse(line,n_vocab));
        if(copy_sequence ? requests.size()!=548 : (anchors ? requests.size()!=160 : (requests.size()<124 || requests.size()>128))) throw std::runtime_error("request denominator");
        std::vector<Result> checks;
        out<<std::setprecision(std::numeric_limits<float>::max_digits10);
        for(size_t i=0;i<requests.size();++i) {
            const auto & r=requests[i];
            auto v=replay(ctx.get(),r,n_vocab,&capture,!anchors && !copy_sequence);
            out<<r.id<<'\t'<<v.next<<'\t'<<r.ids.size();
            for(float x:v.residual) out<<'\t'<<x;
            out<<'\n'; out.flush();
            if(i==0 || i+1==requests.size()) checks.push_back(std::move(v));
            std::cerr<<"TRACE_CAPTURE "<<i+1<<"/"<<requests.size()<<"\n";
        }
        for(size_t i=0;i<2;++i) {
            auto repeat=replay(ctx.get(),requests[i==0?0:requests.size()-1],n_vocab,&capture,!anchors && !copy_sequence);
            if(!exact(checks[i].logits,repeat.logits) || !exact(checks[i].residual,repeat.residual))
                throw std::runtime_error("capture repeat parity");
        }
        ctx.reset();
        cp.cb_eval=nullptr; cp.cb_eval_user_data=nullptr;
        ctx.reset(llama_init_from_model(model.get(),cp));
        if(!ctx) throw std::runtime_error("no-hook context");
        for(size_t i=0;i<2;++i) {
            auto control=replay(ctx.get(),requests[i==0?0:requests.size()-1],n_vocab,nullptr,!anchors && !copy_sequence);
            if(!exact(checks[i].logits,control.logits)) throw std::runtime_error("no-hook logit parity");
        }
        if(!out) throw std::runtime_error("output write");
        std::cerr<<"TRACE_PARITY 2/2 repeat; 2/2 no-hook; width "<<capture.width<<"\n";
        return 0;
    } catch(const std::exception & e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
