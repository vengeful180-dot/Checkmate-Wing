#pragma once
#include "clock.hpp"
#include "qmate.hpp"
#include "endings.hpp"
#include "sprint.hpp"
#include "box.hpp"
#include "../lab/t5/e/order.hpp"
#include <iostream>
#include "cover.hpp"

namespace cm {
struct Ply {
    Board board;
    Changes changes;
    nn::Snapshot snap;
    bool valid=false,mateThreat=false;
    U64 knownChecks=~U64(0);
    Move prior{},best{},kill[2]{},hint{};
    int index=-1,eval=NONE,since_pass=0;
    Move line[PLY_LIMIT+2];
    int length=0;
    void append(Move m,const Ply& next) {
        line[0]=m;
        length=std::min(PLY_LIMIT+1,next.length+1);
        std::copy_n(next.line,length-1,line+1);
    }
};
struct Order : Moves {
    int value[256];
    // Maximize score with the lowest CURRENT slot breaking ties as before.
    // 256 * score - slot fits in int, preserving the > 0 reduction test.
    void put(int i,Move m,int score){a[i]=m;value[i]=score*256-i;}
    int score(int i) const {return (value[i]+i)/256;}
    void add(Move m,int x){put(n,m,x);++n;}
    Move take(int i){
        int best=value[i];
#if defined(__AVX2__)
        // Overlap the last block rather than peeling off a scalar tail.
        // Every load stays inside the live portion of the score array.
        if(n-i>=8){
            auto v=_mm256_loadu_si256((const __m256i*)(value+n-8));
            for(int j=i;j<n-8;j+=8)
                v=_mm256_max_epi32(v,_mm256_loadu_si256((const __m256i*)(value+j)));
            auto u=_mm_max_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
            u=_mm_max_epi32(u,_mm_shuffle_epi32(u,0x4e));
            u=_mm_max_epi32(u,_mm_shuffle_epi32(u,0xb1));
            best=_mm_cvtsi128_si32(u);
        }else
#endif
        {
            for(int j=i+1;j<n;++j)best=std::max(best,value[j]);
        }
        const int k=(-best)&255;
        value[k]=value[i]+i-k;
        value[i]=best+k-i;
        std::swap(a[i],a[k]);
        return a[i];
    }
};

inline U64 search_key(const Board& b){
    // Distinguish each remaining ply near the 50-move limit. A check
    // evasion may draw at halfmove 99 while losing at 93. Keep key 29
    // for prefetches of terminal positions, including saturated FENs.
    const int h=b.half;
    return b.key^tables::zhm[h<80?std::max(0,(h-12)/8):std::min(h,100)-71];
}
inline int moveid(const Board& b,Move m){return id(b.at[m.from()],m.to());}
inline int chess_dist(int a,int b){return std::max(std::abs(rankof(a)-rankof(b)),std::abs(fileof(a)-fileof(b)));}

// Each failed sibling can return a concrete refuting reply. Build a local
// set of actions which invalidate that witness, including moving the target.
struct Witness {
    Move reply{};
    U64 corridor=0;
    int hits=0;
    void learn(const Board& b,Move r){
        if(!r||!b.at[r.from()]||color(b.at[r.from()])==b.stm)return;
        if(r==reply)hits=std::min(4,hits+1);
        else {reply=r;hits=1;corridor=tables::between[r.from()][r.to()];}
    }
    bool removes(Move m) const {
        return m.from()==reply.to()||m.to()==reply.from()||m.to()==reply.to()||(bit(m.to())&corridor);
    }
};
// Conservative check map for quiet pruning. Mark all special moves and
// every lone blocker between our sliders and their king as possible checks.
// An ordinary slider giving direct check cannot have occupied the segment
// from its new square to the king. That would have checked before moving.
struct CheckMap {
    U64 direct[7],blockers;
    bool ready=false;
    void init(const Board& b){
        const int c=b.stm,k=b.king(1-c);
        const U64 o=b.occ();
        direct[PAWN]=tables::pawn[1-c][k];
        direct[KNIGHT]=tables::knight[k];
        direct[BISHOP]=bishop_hits(k,o);
        direct[ROOK]=rook_hits(k,o);
        direct[QUEEN]=direct[BISHOP]|direct[ROOK];
        direct[KING]=tables::king[k];
        blockers=0;
        U64 rays=((rook_hits(k,0)&b.rooks())|(bishop_hits(k,0)&b.bishops()))&b.by[c];
        while(rays){
            U64 line=tables::between[k][pop(rays)]&o;
            if(std::has_single_bit(line))blockers|=line;
        }
        ready=true;
    }
    bool possible(const Board& b,Move m){
        if(!ready)init(b);
        return m.kind()!=NORMAL||(bit(m.from())&blockers)||(bit(m.to())&direct[type(b.at[m.from()])]);
    }
};
class Search {
    const nn::Net& net;
    nn::FrameRefresh refresh;
    Table& tt;
    History& hist;
    EvalCache& cache;
    Budget& budget;
    const Config config;
    const int worker;
    const std::vector<U64>& past; // positions strictly before the root, oldest first
    std::function<void(const std::string&)> send;
    std::unique_ptr<Ply[]> nodes=std::make_unique<Ply[]>(PLY_LIMIT+4);
    U64 visited=0,localq=0,evals=0;
    int sel=0;
    bool stopped=false;
    Move root_first{};
    int root_score=0;
    U64 root_effort[4096]{};
    int reductions[64][64]{};
    bool enter(int ply){
        if(budget.cancel.load(std::memory_order_relaxed))return !(stopped=true);
        if(budget.limits.nodes){
            if(config.threads==1){
                if(visited>=budget.limits.nodes)return !(stopped=true);
            }else if(budget.sharedNodes.fetch_add(1,std::memory_order_relaxed)>=budget.limits.nodes){
                return !(stopped=true);
            }
        }
        if(!(visited&budget.interval)&&budget.elapsed()>=budget.hard){
            budget.cancel.store(true,std::memory_order_relaxed);return !(stopped=true);
        }
        ++visited;sel=std::max(sel,ply);return true;
    }
    // Before the root, a legal move must return to a position seen twice.
    // The target has the opposite side to move from this node.
    std::vector<U64> claimKeys[2];
    void collectClaims(const Board& root){
        const int n=std::min(int(root.half),int(past.size()));
        for(int d=1;d+4<=n;++d){
            U64 key=past[past.size()-d];
            for(int q=d+4;q<=n;q+=2)
                if(key==past[past.size()-q]){
                    claimKeys[(d&1)^1].push_back(key);
                    break;
                }
        }
    }
    Move closingMove(int p,Move excluded={}) const {
        const auto& a=nodes[p];const auto& b=a.board;
        const int us=b.stm;
        // A capture, pawn move or search pass rules out all earlier history.
        const auto& old=claimKeys[p&1];
        if(old.empty()||b.half<p+5||a.since_pass<=p)return {};
        for(U64 men=b.by[us]&~b.bb[PAWN];men;){
            int s=pop(men),pc=b.at[s];
            U64 base=b.key^tables::zside^tables::zpc[pc][s];
            for(U64 dest=attacks(pc,s,b.occ())&~b.occ();dest;){
                int t=pop(dest);
                U64 key=base^tables::zpc[pc][t];
                if(std::find(old.begin(),old.end(),key)==old.end())continue;
                Move m(s,t);Board next=b;
                if(m!=excluded&&next.play(m)&&next.key==key)return m;
            }
        }
        return {};
    }
    // The enemy king cannot approach the promotion corner while our king
    // remains in its closed neighborhood. An off-color bishop and same-file
    // rook pawns cannot protect a promotion there. Return or capture on it.
    static int heldCorner(const Board& b){
        if(!b.bb[PAWN]||b.rooks()||b.bb[KNIGHT])return -1;
        const int defender=std::has_single_bit(b.by[WHITE])?WHITE:BLACK;
        if(!std::has_single_bit(b.by[defender]))return -1;
        const U64 pawns=b.bb[PAWN];
        if((pawns&~FILEA)&&(pawns&~FILEH))return -1;
        int target=relative(1-defender,(pawns&FILEA)?56:63);
        if(!((tables::king[target]|bit(target))&b.by[defender]))return -1;
        constexpr U64 dark=0xaa55aa55aa55aa55ULL;
        if(b.bb[BISHOP]&((bit(target)&dark)?dark:~dark))return -1;
        return target;
    }
    static U64 kingArea(U64 x){
        U64 wide=x|((x&~FILEA)>>1)|((x&~FILEH)<<1);
        return wide|(wide<<8)|(wide>>8);
    }
    // With only blocked pawns, no pawn attack on a piece and no path for
    // either king to capture, all future legal moves are quiet king steps.
    static bool sealedPawns(const Board& b){
        if(b.bb[BISHOP]||b.ep!=64)return false;
        U64 all=b.bb[PAWN],w=b.pcs(WHITE,PAWN),k=b.pcs(BLACK,PAWN);
        if(((w<<8)|(k>>8))&~all)return false;
        U64 guard[2]={pawn_hits(WHITE,w),pawn_hits(BLACK,k)};
        if((guard[0]&b.by[1])||(guard[1]&b.by[0]))return false;
        for(int c=0;c<2;++c){
            U64 zone=b.pcs(c,KING);
            U64 free=~(guard[1-c]|all);
            U64 targets=b.pcs(1-c,PAWN)&~guard[1-c];
            for(;;){
                U64 near=kingArea(zone);
                if(near&targets)return false;
                U64 more=near&free&~zone;
                if(!more)break;
                zone|=more;
            }
        }
        return true;
    }
    static bool exactMajor(const Board& b){
        return b.half>=96&&b.rooks()&&std::popcount(b.occ())==3;
    }
    bool repetition(int p) const {
        const auto& b=nodes[p].board;
        const int stop=std::min({int(b.half),nodes[p].since_pass,p+int(past.size())});
        int hits=0;
        for(int d=4;d<=stop;d+=2){
            U64 key=p>=d?nodes[p-d].board.key:past[past.size()+p-d];
            if(b.key==key && (d<=p||++hits>=2))return true;
        }
        return false;
    }
    bool terminal(int p,int& value) const {
        const auto& b=nodes[p].board;
        if(b.insufficient()){value=0;return true;}
        if(b.half>=100||repetition(p)){
            value=(b.check()&&!b.has_move())?-MATE+p:0;
            return true;
        }
        if(b.bb[PAWN]&&!b.rooks()&&!b.bb[KNIGHT]&&
           (heldCorner(b)>=0||sealedPawns(b))){value=0;return true;}
        if(std::popcount(b.occ())==3){
            if(p==1&&!claimKeys[1].empty()&&std::has_single_bit(b.by[b.stm])&&closingMove(1)){
                value=0;return true;
            }
            if(b.bb[PAWN]&&config.kpk){
                value=kpk(b);
                return true;
            }
            if(b.bb[ROOK]||b.bb[QUEEN]){
                if(b.half>=96)return false;
                if(!b.has_move()){value=b.check()?-MATE+p:0;return true;}
                int s=std::countr_zero(b.bb[ROOK]|b.bb[QUEEN]);
                int us=color(b.at[s]),a=b.king(us),k=b.king(1-us);
                if(b.stm!=us&&chess_dist(k,s)==1&&chess_dist(a,s)>1){value=0;return true;}
                int edge=std::abs(2*fileof(k)-7)+std::abs(2*rankof(k)-7);
                int win=11000+4*edge-8*chess_dist(a,k)+int(type(b.at[s])==QUEEN)*128;
                value=us==b.stm?win:-win;
                return true;
            }
        }
        return false;
    }
    void ensure(int p){
        auto& a=nodes[p];
        if(a.valid)return;
        if(!p)net.reset(a.board,a.snap);
        else {
            ensure(p-1);
            const auto& before=nodes[p-1];
            net.update(before.board,a.board,a.changes,before.snap,a.snap,&refresh);
#ifdef RISE04_VERIFY
            nn::Snapshot full;
            net.reset(a.board,full);
            for(int c=0;c<2;++c)if(std::memcmp(full.v[c],a.snap.v[c],sizeof(I16)*net.s.frame))
                throw std::logic_error("Accumulator mismatch "+a.board.fen());
#endif
        }
        a.valid=true;
    }
    nn::Pair raw(int p){
        auto& a=nodes[p];
        nn::Pair v;
        if(!cache.get(a.board,v)){
            ensure(p);++evals;
            v=net.eval(a.board,a.snap);
            cache.set(a.board,v);
        }
        return v;
    }
    int corrected(const Board& b,nn::Pair v) const {
        int result=v.now+(config.correction?hist.correction(b):0);
        result=sprint::adjust(b,result);
        return (result*(200-std::max(0,int(b.half)-12)))/200;
    }
    bool make(int p,Move m){
        auto& parent=nodes[p];auto& to=nodes[p+1];
        to.board=parent.board;
        if(!to.board.play<true>(m,&to.changes))return false;
        tt.prefetch(search_key(to.board));
        to.knownChecks=~U64(0);
        cache.prefetch(to.board);
        to.valid=false;to.prior=m;to.index=moveid(parent.board,m);to.since_pass=parent.since_pass+1;
        to.hint=Move();to.eval=NONE;to.best=Move();to.length=0;
        return true;
    }
    void null(int p){
        auto& to=nodes[p+1];
        to.board=nodes[p].board;
        to.board.pass();
        to.knownChecks=0;
        to.valid=false;to.changes={};to.prior={};to.index=-1;to.since_pass=0;
        to.best={};to.hint={};to.eval=NONE;to.length=0;
    }
    inline int quiet_history(int p,Move m) const {
        auto& a=nodes[p];
        int i=moveid(a.board,m);
        int score=hist.move[a.board.stm][m.raw&4095]*2;
        if(a.index>=0)score+=hist.cont[a.index][i];
        if(p>=1&&nodes[p-1].index>=0)score+=hist.cont[nodes[p-1].index][i];
        if(p>=3&&nodes[p-3].index>=0)score+=hist.cont[nodes[p-3].index][i]/2;
        return score;
    }
    void train_move(int p,Move m,int reward){
        auto& a=nodes[p];auto& b=a.board;
        int i=moveid(b,m);
        if(b.loud(m))History::add(hist.cap[i][b.victim(m)],reward);
        else{
            History::add(hist.move[b.stm][m.raw&4095],reward);
            if(a.index>=0)History::add(hist.cont[a.index][i],reward);
            if(p>=1&&nodes[p-1].index>=0)History::add(hist.cont[nodes[p-1].index][i],reward*4/5);
            if(p>=3&&nodes[p-3].index>=0)History::add(hist.cont[nodes[p-3].index][i],reward/2);
        }
    }
    void reward(int p,Move good,const Moves& tried,int depth,int gap){
        auto& a=nodes[p];
        int bonus=std::min(2100,104*depth+24*depth*depth+std::clamp(gap,0,180));
        if(!a.board.loud(good)){
            if(good!=a.kill[0]){a.kill[1]=a.kill[0];a.kill[0]=good;}
            if(a.index>=0)hist.counter[a.index]=good;
        }
        train_move(p,good,bonus);
        for(auto m:tried)if(m!=good&&(!a.board.loud(good)||a.board.loud(m)))
            train_move(p,m,-bonus*3/4);
    }
    // A reply need not recapture on the destination. Price the strongest
    // countercapture, including lines discovered by the original attacker.
    int response(const Board& b,Move m,int see) const {
        Board next=b;
        if(!next.play(m))return -60000;
        const int cost=b.gain(m);
        int counter=std::max(0,cost-see);
        const U64 checks=next.checkers();
        const bool chk=checks!=0;
        Moves replies;next.generate<true>(replies,checks);
        for(auto r:replies){
            if(next.gain(r)<=counter||r.to()==m.to())continue;
            int v=next.see(r);
            if(v>counter){
                Board child=next;
                if(child.play(r))counter=v;
            }
        }
        double score=t5e::lean(see,cost-counter,cost,chk,b.victim(m)==PAWN);
        return int(std::clamp(score*7500.,-45000.,45000.));
    }
    // The moving piece threatens a more valuable piece and clears a static exchange test.
    static bool freshThreat(const Board& b,Move m){
        const int pc=b.at[m.from()],t=type(pc);
        U64 targets=t==PAWN ? b.bb[KNIGHT]|b.bb[BISHOP]|b.rooks() :
                    (t==KNIGHT||t==BISHOP) ? b.rooks() :
                    t==ROOK ? b.bb[QUEEN] : 0;
        targets&=b.by[1-b.stm];
        if(!targets)return false;
        U64 attacked=attacks(pc,m.to(),b.occ()^bit(m.from()))&targets;
        return attacked&&(attacked&~attacks(pc,m.from(),b.occ()))&&b.see(m)>=0;
    }
    template<bool Qsearch>void order(int p,Order& out,Move ttmove,U64 checks,int depth){
        auto& a=nodes[p];const auto& b=a.board;
        b.generate<Qsearch>(out,checks);
        if constexpr(Qsearch){
            if(p&&out.n<=1){out.value[0]=0;return;}
        }
        int emitted=0;
        const int c=b.stm;
        const Move counter=a.index>=0?hist.counter[a.index]:Move();
        const U64 enemy_pawns=pawn_hits(1-c,b.pcs(1-c,PAWN));
        for(auto m:out){
            if(!p&&!budget.limits.moves.empty()&&std::find(budget.limits.moves.begin(),budget.limits.moves.end(),m)==budget.limits.moves.end())continue;
            int val=0;
            if(m==ttmove)val=1000000;
            else if(b.loud(m)){
                int gain=b.gain(m),cost=EXCHANGE[type(b.at[m.from()])];
                int caphist=hist.cap[moveid(b,m)][b.victim(m)];
                int see=(!Qsearch&&((config.response&&depth>=3)||gain<cost))?b.see(m):0;
                val=(see>=-40?150000:-110000)+gain*18-cost/8+caphist;
                if(!Qsearch&&config.response&&depth>=3&&b.capture(m))val+=response(b,m,see);
                if(m.promotion()&&m.kind()!=QUEEN)val-=65000;
                if(m==a.hint)val+=40000;
            }else if(m==a.hint)val=92000;
            else if(m==a.kill[0])val=86000;
            else if(m==a.kill[1])val=80000;
            else if(!Qsearch&&!checks)val=0;
            else{
                val=quiet_history(p,m)+(counter==m?9000:0);
                if(type(b.at[m.from()])!=PAWN){
                    if(bit(m.from())&enemy_pawns)val+=5500;
                    if(bit(m.to())&enemy_pawns)val-=6000;
                }
                if(m.kind()==CASTLE)val+=2100;
                if(worker&&p<3)val+=int((U32(m.raw)*12593u+U32(worker)*3571u)%1801)-900;
            }
            out.put(emitted++,m,val);
        }
        out.n=emitted;
    }
    int quiesce(int p,int alpha,int beta){
        auto& a=nodes[p];auto& b=a.board;
        a.length=0;a.best={};
        if(!enter(p))return 0;
        ++localq;
        int value;
        if(terminal(p,value))return value;
        if(p>=PLY_LIMIT)return b.check()?0:corrected(b,raw(p));
        alpha=std::max(alpha,-MATE+p);
        beta=std::min(beta,MATE-p-1);
        if(alpha>=beta)return alpha;
        // Near a claim, stand pat can incorrectly bypass every legal draw.
        const bool resolve=b.half>=98||exactMajor(b);
        Move cycle;
        if(alpha<0&&b.half>=3&&(cycle=closingMove(p))){
            if(beta<=0){a.best=cycle;return 0;}
        }
        U64 key=search_key(b);
        auto hit=tt.probe(key,p);
        if(beta-alpha==1&&b.half<90&&hit.cuts(alpha,beta)){a.best=hit.move;return hit.score;}
        const U64 checks=a.knownChecks==~U64(0)?b.checkers():a.knownChecks;
        const int orig=alpha;
        int stand=-INF,best=-INF;
        if(!checks&&!resolve){
            if(b.stalemate())return 0;
            stand=corrected(b,raw(p));best=stand;
            a.eval=stand;
            if(stand>=beta){
                if(!hit.bound)tt.store(key,p,0,best,LOWER,{});
                return best;
            }
            if(Move mate=direct_mate(b)){
                a.best=a.line[0]=mate;a.length=1;
                tt.store(key,p,0,MATE-p-1,EXACT,mate);
                return MATE-p-1;
            }
            alpha=std::max(alpha,stand);
        }else a.eval=NONE;
        if(cycle&&best<0){
            a.best=cycle;a.line[0]=cycle;a.length=1;
            alpha=best=0;
        }
        Order todo;
        if(resolve)order<false>(p,todo,hit.move,checks,0);
        else order<true>(p,todo,hit.move,checks,0);
        int legal=0;
        for(int i=0;i<todo.n;i++){
            Move m=todo.take(i);
            if(!checks&&!resolve&&!m.promotion()&&m!=hit.move&&std::abs(alpha)<MATE_BOUND){
                if(stand+b.gain(m)+140<alpha)continue;
                if(b.gain(m)<EXCHANGE[type(b.at[m.from()])] && b.see(m)<-45)continue;
            }
            if(!make(p,m))continue;
            ++legal;
            int v=-quiesce(p+1,-beta,-alpha);
            if(stopped)return 0;
            if(v>best){
                best=v;a.best=m;
                if(v>alpha){
                    alpha=v;a.append(m,nodes[p+1]);
                    if(v>=beta)break;
                }
            }
        }
        if((checks||resolve)&&!legal)return checks?-MATE+p:0;
        if(cycle&&a.best==cycle)return best;
        tt.store(key,p,0,best,best>=beta?LOWER:best>orig?EXACT:UPPER,a.best);
        return best;
    }
    int search(int p,int depth,int alpha,int beta,bool cut,bool may_pass,int extensions,Move excluded={}){
        if(depth<=0||(p&&!excluded&&exactMajor(nodes[p].board)))return quiesce(p,alpha,beta);
        auto& a=nodes[p];const auto& b=a.board;
        a.length=0;a.best={};
        if(!enter(p))return 0;
        const bool root=!p,pv=beta-alpha>1;
        int value;
        if(!root&&terminal(p,value))return value;
        if(p>=PLY_LIMIT)return b.check()?0:corrected(b,raw(p));
        if(!root){
            alpha=std::max(alpha,-MATE+p);
            beta=std::min(beta,MATE-p-1);
            if(alpha>=beta)return alpha;
        }
        const int orig=alpha;
        const U64 key=search_key(b);
        Move cycle;
        if(!root&&alpha<0&&b.half>=3&&(cycle=closingMove(p,excluded))){
            if(beta<=0){a.best=cycle;return 0;}
        }
        const auto hit=excluded?Hit{}:tt.probe(key,p);
        Move ttmove=root&&root_first?root_first:hit.move;
        if(cycle)ttmove=cycle;
        if(!pv&&hit.depth>=depth&&hit.cuts(alpha,beta)&&b.half<90){
            a.best=hit.move;return hit.score;
        }
        U64 checks=a.knownChecks==~U64(0)?b.checkers():a.knownChecks;
        nn::Pair v{0,0};
        int ev=NONE,tempo=0;
        if(!checks){
            v=raw(p);ev=corrected(b,v);
            tempo=config.initiative?std::clamp(v.tempo()-15,0,180):0;
        }
        a.eval=ev;
        bool improving=!checks&&p>=2&&nodes[p-2].eval!=NONE&&ev>nodes[p-2].eval;
        if(!pv&&!checks&&!excluded&&!a.mateThreat&&b.half<98&&std::abs(beta)<10000){
            if(depth<=7&&ev-(82*depth-40*int(improving)+tempo)>=beta)
                return b.stalemate()?0:(2*ev+beta)/3;
            if(depth<=2&&ev+225*depth+tempo<alpha){
                int q=quiesce(p,alpha,beta);
                if(stopped||q<=alpha)return q;
                a.best={};a.length=0;
            }
            if(may_pass&&b.half<90&&depth>=3&&ev>=beta+tempo/3&&
               (b.by[b.stm]&~(b.bb[PAWN]|b.bb[KING]))&&a.since_pass>0&&
               (hit.bound!=UPPER||hit.score>=beta||hit.depth<depth-2)){
                if(b.stalemate())return 0;
                null(p);
                int r=3+depth/4+std::min(3,(ev-beta)/165);
                int n=-search(p+1,depth-r,-beta,1-beta,!cut,false,extensions);
                if(stopped)return 0;
                if(n>=beta){
                    if(depth<11)return n>=MATE_BOUND?beta:n;
                    int alt=search(p,depth-r,beta-1,beta,false,false,extensions);
                    a.best={};a.length=0;a.eval=ev;
                    if(stopped)return 0;
                    if(alt>=beta)return n>=MATE_BOUND?beta:n;
                }
            }
        }
        if(!root&&!excluded&&!ttmove&&depth>=5&&!checks&&(pv||cut))--depth;
        int special=0;
        if(!cycle&&config.singular&&!root&&!excluded&&depth>=6&&ttmove&&hit.depth>=depth-3&&
            (hit.bound&LOWER)&&std::abs(hit.score)<10000&&extensions<10){
            int target=hit.score-2*depth;
            int verify=search(p,(depth-1)/2,target-1,target,true,false,extensions,ttmove);
            a.best={};a.length=0;a.eval=ev;
            if(stopped)return 0;
            if(verify<target)special=1+int(!pv&&verify<target-55&&extensions<6);
            else if(target>=beta&&!pv)return target;
            else if(hit.score>=beta&&!pv)special=-1;
        }
        Order moves;order<false>(p,moves,ttmove,checks,depth);
        nodes[p+1].kill[0]=nodes[p+1].kill[1]=Move{};
        Witness witness;
        Moves attempted;
        int played=0,quiet_tried=0,best=-INF;
        // The zero score marks an ordinary quiet. Defer its history and
        // geometry until captures, the hash move and killers fail to cut.
        bool pendingCover=!checks;
        const int qlim=(3+depth*depth)/(improving?1:2);
        CheckMap checksAfter;
        bool canTrim=depth<=2&&!root&&!pv&&!checks&&!excluded&&b.half<98;
        for(int i=0;i<moves.n;i++){
            // At depths 1 and 2 witnesses never learn. Once quiet pruning
            // activates it remains in force. If retained scores tie, keep
            // the entire list so skipped swaps still break ties identically.
            if(canTrim&&quiet_tried>=qlim&&best>-MATE_BOUND){
                canTrim=false;
                int keep[8],count=0;
                for(int j=i;j<moves.n;++j){
                    Move candidate=moves.a[j];
                    if(!b.loud(candidate)&&candidate!=ttmove&&candidate!=a.kill[0]&&
                       candidate!=a.kill[1]&&!checksAfter.possible(b,candidate))continue;
                    if(count==8){count=-1;break;}
                    for(int t=0;t<count;++t)
                        if(moves.score(keep[t])==moves.score(j)){count=-1;break;}
                    if(count<0)break;
                    keep[count++]=j;
                }
                if(count==0)break;
                if(count>0){
                    for(int t=0;t<count;++t){
                        int j=keep[t];
                        moves.put(i+t,moves.a[j],moves.score(j));
                    }
                    moves.n=i+count;
                }
            }
            Move m=moves.take(i);
            if(pendingCover&&!moves.score(i)){
                pendingCover=false;
                cover::Pressure pressure;
                pressure.prepare(b);
                const Move counter=a.index>=0?hist.counter[a.index]:Move();
                static constexpr I16 zero[TYPES]{};
                auto continuation=[&](int q){
                    return q>=0&&nodes[q].index>=0 ? hist.cont[nodes[q].index] : zero;
                };
                const I16 *last=continuation(p),*second=continuation(p-1),*fourth=continuation(p-3);
                const I16 *primary=hist.move[b.stm];
                for(int j=i;j<moves.n;j++){
                    Move q=moves.a[j];
                    if(moves.score(j)||b.loud(q))continue;
                    int idm=moveid(b,q);
                    int x=primary[q.raw&4095]*2+last[idm]+second[idm]+fourth[idm]/2+(counter==q?9000:0);
                    x+=24*pressure.score(b,q);
                    if(worker&&p<3)x+=int((U32(q.raw)*12593u+U32(worker)*3571u)%1801)-900;
                    moves.put(j,q,x);
                }
                m=moves.take(i);
            }
            if(m==excluded)continue;
            const bool loud=b.loud(m),priority=(m==ttmove||m==a.kill[0]||m==a.kill[1]);
            int history=loud?hist.cap[moveid(b,m)][b.victim(m)]:quiet_history(p,m);
            bool rescue=witness.reply&&witness.removes(m);
            bool skip=false;
            if(played>0&&!root&&!checks&&!excluded&&best>-MATE_BOUND&&!priority&&b.half<98){
                if(!loud){
                    skip=(!pv&&depth<=7&&quiet_tried>=qlim&&!rescue)
                        ||(depth<=5&&ev+95+95*depth+history/125+tempo<alpha&&!rescue)
                        ||(!pv&&depth<=4&&history<-2500*depth)
                        ||(depth<=5&&!rescue&&b.see(m)<-67*depth);
                }else skip=depth<=5&&!m.promotion()&&b.see(m)<-80*depth;
            }
            if(skip&&!checksAfter.possible(b,m))continue;
            if(!make(p,m))continue;
            auto& child=nodes[p+1];
            child.knownChecks=child.board.checkers();
            bool check=child.knownChecks!=0;
            if(skip&&!check)continue;
            const U64 initial=visited;
            // The opponent could be mated immediately after a pass. Keep
            // the first reply at normal search depth and verify defenses.
            child.mateThreat=root&&!check&&mate_threat(child.board);
            int ext=m==ttmove?special:0;
            if(!ext&&child.mateThreat)ext=1;
            if(!ext&&checks&&extensions<9&&(played==0||depth<=4))ext=1;
            const int d=std::max(0,depth-1+ext);
            const int ex=extensions+std::max(0,ext);
            ++played;quiet_tried+=!loud;
            attempted.push(m);
            if(config.relay&&witness.reply&&!rescue&&witness.hits>=1)
                child.hint=witness.reply;
            int score;
            if(played==1)
                score=-search(p+1,d,-beta,-alpha,pv?false:!cut,true,ex);
            else{
                int reduce=0;
                if(depth>=3&&played>2+int(pv)&&!check&&!checks&&!child.mateThreat&&d>1){
                    int r=reductions[std::min(63,depth)][std::min(63,played)];
                    r+=int(cut)+int(!improving)-int(pv)-int(priority);
                    if(loud)r-=2+int(moves.value[i]>0);
                    r-=std::clamp(history/(loud?4300:6400),-2,2);
                    if(config.relay&&witness.hits>=2){
                        // Moves rescuing a repeatedly attacked square receive
                        // a full extra ply relative to otherwise similar moves.
                        r+=rescue?-1:int(!pv&&!loud&&witness.hits>=3);
                    }
                    reduce=std::clamp(r,0,d-1);
                    if(reduce&&!loud&&freshThreat(b,m))--reduce;
                }
                score=-search(p+1,d-reduce,-alpha-1,-alpha,true,true,ex);
                if(!stopped&&reduce&&score>alpha){
                    score=-search(p+1,d,-alpha-1,-alpha,!cut,true,ex);
                }
                if(!stopped&&pv&&score>alpha&&score<beta)
                    score=-search(p+1,d,-beta,-alpha,false,true,ex);
            }
            if(stopped)return 0;
            if(root)root_effort[m.raw&4095]+=visited-initial;
            if(config.relay&&score<=alpha&&depth>=3&&child.best)witness.learn(b,child.best);
            if(score>best){
                best=score;a.best=m;
                if(score>alpha){
                    alpha=score;a.append(m,child);
                    if(root)root_score=score;
                    if(alpha>=beta){
                        if(!excluded)reward(p,m,attempted,depth,score-beta);
                        break;
                    }
                }
            }
        }
        if(!played)return excluded?orig:checks?-MATE+p:0;
        if(excluded||(cycle&&a.best==cycle))return best;
        const int bound=best>=beta?LOWER:best>orig?EXACT:UPPER;
        if(!root||budget.limits.moves.empty())tt.store(key,p,depth,best,bound,a.best);
        if(config.correction&&!root&&!checks&&a.best&&!b.loud(a.best)&&std::abs(best)<2000&&
           (bound==EXACT||(bound==UPPER&&best<ev)||(bound==LOWER&&best>ev)))
            hist.learn(b,depth,best-v.now);
        return best;
    }
    void report(const Result& r,bool lower=false) const {
        if(!send||worker)return;
        long ms=std::max<long>(1,long(budget.elapsed()));
        std::ostringstream line;
        line<<"info depth "<<r.depth<<" seldepth "<<r.seldepth<<" score "<<uci_score(r.value)<<(lower?" lowerbound":"")
            <<" nodes "<<visited<<" nps "<<(visited*1000/ms)<<" hashfull "<<tt.hashfull()<<" time "<<ms<<" pv";
        for(auto m:r.line)line<<' '<<m.uci();
        send(line.str());
    }
public:
    Search(const nn::Net& model,Table& table,Memory& memory,Budget& clock,Config cfg,int index,
           const Board& b,const std::vector<U64>& history,std::function<void(const std::string&)> log):
        net(model),tt(table),hist(memory.hist),cache(memory.cache),budget(clock),config(cfg),
        worker(index),past(history),send(std::move(log)){
        nodes[0].board=b;nodes[0].since_pass=100+pastsafe();
        collectClaims(b);
        for(int d=1;d<64;d++)for(int n=1;n<64;n++)reductions[d][n]=int(.18+std::log(double(d))*std::log(double(n))/2.1);
    }
    int pastsafe() const {return int(std::min<size_t>(past.size(),256));}
    Result solve(){
        const auto& g=budget.limits;
        auto& a=nodes[0];auto& b=a.board;
        Moves ms,legal;b.generate(ms);
        for(auto m:ms){
            if(!g.moves.empty()&&std::find(g.moves.begin(),g.moves.end(),m)==g.moves.end())continue;
            Board next=b;
            if(next.play(m))legal.push(m);
        }
        Result r;
        if(!legal.n){r.value=b.check()?-MATE:0;report(r);return r;}
        r.move=legal.a[worker%legal.n];
        r.line.push_back(r.move);
        if(b.half>=100||repetition(0)||b.insufficient()){report(r);return r;}
        if(std::has_single_bit(b.by[b.stm])){
            int target=heldCorner(b);
            if(target>=0){
                for(auto m:legal)if(m.to()==target||m.from()==target){
                    r.move=m;r.line={m};r.value=0;r.depth=1;
                    if(enter(0))r.nodes=visited;
                    report(r);return r;
                }
            }
        }
        // Against a bare king the generic evaluator stops after one child.
        // Leave explicit depth, mate and move-selection requests untouched.
        if(!g.infinite&&!g.depth&&!g.mate&&g.moves.empty()&&b.half<96&&box::applies(b)
           &&(!g.nodes||g.nodes>=(b.bb[ROOK]?11000ULL:320ULL))){
            if(worker)return r;
            if(enter(0)){
                Move win=box::choose(b,past,[&](int p){return enter(p);});
                if(win&&std::find(legal.begin(),legal.end(),win)!=legal.end()){
                    Board after=b;
                    if(after.play(win)&&(claimKeys[1].empty()||(make(0,win)&&!closingMove(1)))){
                        r.move=win;r.line={win};
                        r.value=(after.check()&&!after.has_move())?MATE-1:(b.half==99?0:11000);
                        r.nodes=visited;r.depth=1;r.seldepth=sel;
                        report(r);
                        return r;
                    }
                }
            }
        }
        int stable=0;
        int maxdepth=g.depth?std::min(g.depth,PLY_LIMIT-2):PLY_LIMIT-2;
        for(int depth=1;depth<=maxdepth;depth++){
            if(worker&&depth>3&&depth<maxdepth&&(depth+worker)%5==0)continue;
            sel=0;
            int span=depth>=5?24:INF;
            int alpha=std::max(-INF,r.value-span),beta=std::min(INF,r.value+span);
            int score=0;
            Result partial;
            for(;;){
                score=search(0,depth,alpha,beta,false,true,0);
                // Only an alpha raise from a finished root child sets a.line.
                // Keep that lower bound across a fail-high retry. A fail-low
                // invalidates it. Never take the interrupted child's score.
                if(a.length&&(stopped||score>=beta)){
                    partial.move=a.line[0];
                    partial.value=root_score;
                    partial.line.assign(a.line,a.line+a.length);
                }
                if(stopped){
                    // The first completed child of a retry was the provisional
                    // leader. If no child raised alpha, that leader's older
                    // lower bound has already been contradicted.
                    if(!a.length&&a.best)partial.move={};
                    if(partial.move&&partial.move!=r.move&&r.value<MATE_BOUND&&partial.value>-MATE_BOUND){
                        partial.depth=depth;partial.seldepth=sel;
                        r=std::move(partial);
                        report(r,true);
                    }
                    break;
                }
                if(score<=alpha){
                    partial.move={};
                    alpha=std::max(-INF,score-span);
                }
                else if(score>=beta){beta=std::min(INF,score+span);if(a.best)root_first=a.best;}
                else break;
                span=std::min(INF,span*2);
            }
            if(stopped)break;
            if(!a.best)break;
            stable=r.move==a.best?stable+1:0;
            const int wobble=std::abs(score-r.value);
            r.move=root_first=a.best;
            r.line.assign(a.line,a.line+a.length);
            if(r.line.empty())r.line.push_back(r.move);
            r.value=score;r.depth=depth;r.seldepth=sel;
            report(r);
            if(exactMajor(b))break;
            double f=double(root_effort[r.move.raw&4095])/std::max<U64>(visited,1);
            if(!g.infinite&&((legal.n==1&&depth>=3&&budget.dynamic)||
               (std::abs(score)>=MATE_BOUND&&MATE-std::abs(score)<=depth)||
               (g.mate&&depth>=g.mate*2)||budget.done(depth,stable,wobble,f)))break;
        }
        r.nodes=visited;r.qnodes=localq;r.evals=evals;
        return r;
    }
};
class Engine {
    std::vector<std::unique_ptr<Memory>> mem;
public:
    Table table;
    nn::Net net;
    Config config;
    Engine(){tables::init();clear();}
    void clear(){
        table.clear();
        mem.clear();
        for(int k=0;k<config.threads;k++)mem.push_back(std::make_unique<Memory>());
    }
    void load(const std::filesystem::path& file){
        net=nn::Net::read(file);
        clear();
    }
    Result run(const Board& b,const std::vector<U64>& history,const Limits& limits,std::atomic<bool>& cancel,
               std::function<void(const std::string&)> send={}){
        if(!net.ready())throw std::runtime_error("a trained model is required");
        table.advance();
        Budget budget(limits,b,config.overhead,cancel);
        std::vector<Result> r(config.threads);
        std::vector<std::thread> helpers;
        auto work=[&](int i){
            Search job(net,table,*mem[i],budget,config,i,b,history,send);
            r[i]=job.solve();
        };
        for(int i=1;i<config.threads;i++)helpers.emplace_back(work,i);
        work(0);
        cancel.store(true,std::memory_order_relaxed);
        for(auto& t:helpers)t.join();
        for(int i=1;i<config.threads;i++){
            r[0].nodes+=r[i].nodes;r[0].qnodes+=r[i].qnodes;r[0].evals+=r[i].evals;
        }
        return r[0];
    }
};
}
