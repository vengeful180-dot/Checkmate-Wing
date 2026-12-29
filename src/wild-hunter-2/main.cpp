#include "search.hpp"
#include <condition_variable>
#include <mutex>
#include <cctype>
#include <string>
#include <filesystem>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
namespace fs=std::filesystem;
using namespace cm;
namespace {
std::mutex output;
void line(const std::string& msg){
    std::lock_guard<std::mutex> guard(output);
    std::cout<<msg<<std::endl;
}
std::string lower(std::string s){
    for(auto& c:s)c=char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
int64_t number(std::string_view text,int64_t low,int64_t high){
    int64_t n=0;
    auto [e,ec]=std::from_chars(text.data(),text.data()+text.size(),n);
    if(ec!=std::errc{}||e!=text.data()+text.size())throw std::invalid_argument("invalid integer");
    return std::clamp(n,low,high);
}
bool boolean(std::string v){
    if(lower(v)=="true"||v=="1")return true;
    if(lower(v)=="false"||v=="0")return false;
    throw std::invalid_argument("expected true or false");
}
struct UCI {
    Engine engine;
    Board b=Board::fen(START);
    std::vector<U64> history;
    std::string prefix;
    std::atomic<bool> stop{false};
    std::mutex gate;
    std::condition_variable changed;
    bool busy=false,closing=false;
    Limits pending;
    std::thread task;
    fs::path model;
    explicit UCI(fs::path file):model(std::move(file)){
        // Use the settings from the one-thread matches when no GUI options are set.
        engine.table.resize(64);
        engine.config.overhead=10;
        engine.config.kpk=false;
        engine.load(model);
        task=std::thread([this]{
            std::unique_lock lock(gate);
            for(;;){
                changed.wait(lock,[&]{return busy||closing;});
                if(closing)return;
                lock.unlock();
                try {
                    auto r=engine.run(b,history,pending,stop,line);
                    line("bestmove "+r.move.uci());
                } catch(const std::exception& e){line(std::string("info string search failed ")+e.what());line("bestmove 0000");}
                lock.lock();
                busy=false;
                changed.notify_one();
            }
        });
    }
    void halt(){
        stop.store(true,std::memory_order_relaxed);
        std::unique_lock lock(gate);
        changed.wait(lock,[&]{return !busy;});
    }
    ~UCI(){
        halt();
        {std::lock_guard lock(gate);closing=true;}
        changed.notify_one();
        task.join();
    }
    void hello(){
        line("id name Checkmate Wing Wild Hunter 2.0");
        line("id author Project Checkmate");
        line("option name Hash type spin default 64 min 1 max 4096");
        line("option name Threads type spin default 1 min 1 max 24");
        line("option name Move Overhead type spin default 10 min 0 max 5000");
        line("option name EvalFile type string default "+model.string());
        line("option name Clear Hash type button");
        line("option name KPK type check default false");
        for(std::string key:{"Relay","Response","Initiative","Correction","Singular"})
            line("option name "+key+" type check default true");
        line("uciok");
    }
    void position(std::istringstream& in,const std::string& raw){
        std::string cmd,s;
        Board next;
        std::vector<U64> recent;
        // A validated prefix includes the FEN, moves delimiter and at least one move.
        // Require a token boundary so a changed final move never passes as an append.
        const auto n=prefix.size();
        bool append=n&&raw.starts_with(prefix)&&(raw.size()==n||raw[n]==' '||raw[n]=='\t');
        if(append){
            if(!in.seekg(std::streamoff(n)))throw std::invalid_argument("invalid position");
            next=b;recent=history;
        }else if(in>>cmd&&cmd=="startpos"){
            next=Board::fen(START);
            if(in>>s&&s!="moves")throw std::invalid_argument("expected moves");
        }else if(cmd=="fen"){
            std::string f;
            while(in>>s&&s!="moves"){if(!f.empty())f+=' ';f+=s;}
            next=Board::fen(f);
        }else throw std::invalid_argument("expected startpos or fen");
        while(in>>s){
            Move m=next.lookup(s);
            if(!m)throw std::invalid_argument("illegal move "+s);
            recent.push_back(next.key);
            if(!next.play(m))throw std::logic_error("illegal move");
            if(next.half==0)recent.clear();
            append=true;
        }
        if(append)prefix=raw;
        else prefix.clear();
        b=next;history=std::move(recent);
    }
    void option(std::istringstream& in){
        std::string arg,key,val;
        if(!(in>>arg)||arg!="name")throw std::invalid_argument("expected name");
        while(in>>arg&&arg!="value"){if(!key.empty())key+=' ';key+=lower(arg);}
        std::getline(in>>std::ws,val);
        auto& c=engine.config;
        if(key=="hash"){engine.table.resize(number(val,1,4096));return;}
        if(key=="threads"){c.threads=number(val,1,24);engine.clear();return;}
        if(key=="clear hash"){engine.clear();return;}
        if(key=="move overhead"){c.overhead=number(val,0,5000);return;}
        if(key=="evalfile"){engine.load(val);return;}
        if(key=="relay")c.relay=boolean(val);
        else if(key=="response")c.response=boolean(val);
        else if(key=="initiative")c.initiative=boolean(val);
        else if(key=="correction")c.correction=boolean(val);
        else if(key=="kpk")c.kpk=boolean(val);
        else if(key=="singular")c.singular=boolean(val);
        else throw std::invalid_argument("unknown option "+key);
        engine.clear();
    }
    void divide(int depth){
        U64 total=0;Moves ms;b.generate(ms);
        if(depth<1)total=1;
        else for(auto m:ms){
            Board child=b;
            if(!child.play(m))continue;
            auto n=perft(child,depth-1);
            line(m.uci()+": "+std::to_string(n));total+=n;
        }
        line("Nodes searched: "+std::to_string(total));
    }
    void go(std::istringstream& in){
        Limits g;std::string token;
        auto get=[&](int64_t lo,int64_t hi){
            std::string str;if(!(in>>str))throw std::invalid_argument("missing limit");
            return number(str,lo,hi);
        };
        bool select=false;
        while(in>>token){
            if(token=="depth")g.depth=get(1,PLY_LIMIT-2);
            else if(token=="nodes")g.nodes=get(1,INT64_MAX);
            else if(token=="mate")g.mate=get(1,62);
            else if(token=="movetime")g.movetime=get(0,INT32_MAX);
            else if(token=="wtime")g.wtime=get(0,INT32_MAX);
            else if(token=="btime")g.btime=get(0,INT32_MAX);
            else if(token=="winc")g.winc=get(0,INT32_MAX);
            else if(token=="binc")g.binc=get(0,INT32_MAX);
            else if(token=="movestogo")g.mtg=get(1,1000);
            else if(token=="infinite")g.infinite=true;
            else if(token=="perft"){divide(get(0,10));return;}
            else if(token=="searchmoves")select=true;
            else if(select){
                Move m=b.lookup(token);
                if(!m)throw std::invalid_argument("illegal root move");
                g.moves.push_back(m);
            }else throw std::invalid_argument("unknown go limit "+token);
        }
        if(select&&g.moves.empty())throw std::invalid_argument("empty searchmoves");
        if(!g.depth&&!g.nodes&&g.movetime<0&&g.wtime<0&&g.btime<0&&!g.mate)g.infinite=true;
        // Publish the original timestamp. halt() drains this job before any mutation.
        std::lock_guard lock(gate);
        pending=std::move(g);
        stop.store(false,std::memory_order_relaxed);
        busy=true;
        changed.notify_one();
    }
    void loop(){
        std::string input;
        while(std::getline(std::cin,input)){
            if(!input.empty()&&input.back()=='\r')input.pop_back();
            try{
                std::istringstream in(input);std::string cmd;
                if(!(in>>cmd))continue;
                if(cmd=="isready"){line("readyok");continue;}
                if(cmd=="uci"){hello();continue;}
                if(cmd=="debug"||cmd=="ponderhit")continue;
                halt();
                if(cmd=="quit")break;
                if(cmd=="ucinewgame"){engine.clear();history.clear();prefix.clear();}
                else if(cmd=="position")position(in,input);
                else if(cmd=="setoption")option(in);
                else if(cmd=="go")go(in);
                else if(cmd=="d")line("Fen: "+b.fen());
                else if(cmd=="eval"){
                    auto v=engine.net.eval(b);
                    line("info string static cp "+std::to_string(v.now)+" opposite "+std::to_string(v.other)+" initiative "+std::to_string(v.tempo()));
                }else if(cmd=="model"){
                    auto& net=engine.net;
                    line("info string model "+net.source+" parameters "+std::to_string(net.s.params+nn::ORDERING+net.guide.shape.count+net.quiet13.count())+" payload_bytes "+std::to_string(net.bytes()));
                }
            }catch(const std::exception& e){line(std::string("info string rejected ")+e.what());}
        }
        halt();
    }
};
}
int main(int argc,char** argv){
    try{
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        tables::init();
#ifdef _WIN32
        // Chess GUIs can set an unrelated working directory or a short argv[0].
        std::wstring module(32768, L'\0');
        const auto count=GetModuleFileNameW(nullptr, module.data(), DWORD(module.size()));
        if(!count || count>=module.size())throw std::runtime_error("Cannot locate Wing executable");
        module.resize(count);
        fs::path exe(module);
#else
        fs::path exe=fs::exists("/proc/self/exe")?fs::canonical("/proc/self/exe"):fs::absolute(argv[0]);
#endif
        fs::path model=exe.parent_path().parent_path()/"models/runs/wild-hunter-2/play.cmn";
        if(!fs::exists(model))model="models/runs/wild-hunter-2/play.cmn";
        if(argc==3&&std::string(argv[1])=="--model")model=argv[2];
        else if(argc!=1){std::cerr<<"Usage: checkmate [--model PATH]\n";return 2;}
        UCI app(model);
        app.loop();
        return 0;
    } catch(const std::exception& e){std::cerr<<"Checkmate: "<<e.what()<<'\n';return 1;}
}
