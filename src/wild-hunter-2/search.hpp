#pragma once
#include "clock.hpp"
#include <exception>
#include "tokens.hpp"
#include "latent.hpp"
#include "trim.hpp"
#include "value.hpp"
#include "prism.hpp"
#include "crown_time.hpp"
#include "qmate.hpp"
#include "endings.hpp"
#include "fortress.hpp"
#include "sprint.hpp"
#include "box.hpp"
#include "../lab/t5/e/order.hpp"
#include <iostream>
#include "cover.hpp"
#include "crown15_weights.hpp"

namespace cm {
inline constexpr int velocityPolicy=528;
enum SearchOptions {
    SWEEP=1,EVADE=2,SCOUT=4,TRUST=8,REFUTE=16,PROOF=32,PRIOR=64,PATH=128,PACE=256,CROSS=512
};
struct Ply {
    int siblingCutoffs=0;
    Board board;
    Changes changes;
    U64 knownChecks=~U64(0);
    nn::Snapshot snap;
    nn::FrameRefresh::Maps maps;
    bool valid=false,mateThreat=false,firstQuiet=false;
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
// Private to one worker and one go. A normal quiet can change the
// mover's attacks on opposing pieces and king escapes. Share residuals
// between occurrences with the same piece, destination and contact changes.
struct ThreatCorrection {
    struct Event { int index=-1,value=0; };
    I16 bias[8*TYPES]{};
    Event read(const Ply& a,bool enabled) const {
        const auto& b=a.board;
        if(!enabled||a.index<0||a.prior.kind()!=NORMAL||a.changes.sub[1].pc||
           b.half>=64||!(b.bb[KNIGHT]|b.bb[BISHOP]|b.rooks()))return {};
        const int to=a.prior.to(),from=a.prior.from(),pc=b.at[to];
        const U64 occ=b.occ(),men=b.by[b.stm],ring=tables::king[b.king(b.stm)];
        const U64 old=attacks(pc,from,occ^bit(to)^bit(from));
        const U64 now=attacks(pc,to,occ);
        const U64 fresh=now&~old,lost=old&~now;
        const int code=int(bool(fresh&men)) + 2*int(bool(fresh&((men&~b.bb[PAWN])|ring)))
                     + 4*int(bool(lost&(men|ring)));
        const int i=8*a.index+code;
        return {i,int(bias[i])/512};
    }
    void update(Event e,int depth,int residual){
        if(e.index<0)return;
        // Estimate the error left after ordinary correction, using the
        // prediction at node entry. Bound the added score to 24 cp.
        I16& v=bias[e.index];
        const int target=128*std::clamp(residual+e.value,-96,96);
        v=I16(v+(target-v)*std::min(depth+1,8)/16);
    }
};
struct Order : Moves {
    int value[256];
    // Maximize score with the lowest CURRENT slot breaking ties as before.
    // 256 * score - slot fits in int, preserving the > 0 reduction test.
    void put(int i,Move m,int score){a[i]=m;value[i]=score*256-i;}
    int score(int i) const {return (value[i]+i)/256;}
    void add(Move m,int x){put(n,m,x);++n;}
#if defined(__AVX2__) && defined(__BMI2__)
    // Outside check a normal quiet gets zero on the first pass, unless it
    // matches the table move, the hint or a killer. Classify 16 candidates
    // together, leaving all exceptions to the original scalar scorer.
    template<class Rank>
    void staged(U64 occupied,Move table,Move hint,Move first,Move second,Rank rank){
        static_assert(sizeof(MoveSlot)==2 && std::is_trivially_copyable_v<MoveSlot>);
        const auto ranks=_mm256_set1_epi64x(occupied);
        const auto files=_mm256_set1_epi64x(0x8040201008040201ULL);
        const auto sevens=_mm256_set1_epi16(7);
        const auto offsets=_mm256_setr_epi32(0,-1,-2,-3,-4,-5,-6,-7);
        // The last group may overlap its predecessor. Duplicate bits and
        // zero-score stores are identical. Evaluate each exception once.
        U64 exceptions=0;
        for(int next=0;next<n;next+=16){
            const int i=std::min(next,n-16);
            const auto m=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+i));
            const auto r=_mm256_and_si256(_mm256_srli_epi16(m,9),sevens);
            const auto f=_mm256_and_si256(_mm256_srli_epi16(m,6),sevens);
            // A word's low byte contains the destination occupancy bit.
            // Its high byte is irrelevant and discarded by the final mask.
            const auto victims=_mm256_and_si256(_mm256_shuffle_epi8(ranks,r),
                                                _mm256_shuffle_epi8(files,f));
            const auto empty=_mm256_cmpeq_epi8(victims,_mm256_setzero_si256());
            const auto normal=_mm256_cmpeq_epi16(_mm256_srli_epi16(m,13),_mm256_setzero_si256());
            auto matches=[&](Move x){return _mm256_cmpeq_epi16(m,_mm256_set1_epi16(x.raw));};
            const auto special=_mm256_or_si256(_mm256_or_si256(matches(table),matches(hint)),
                                               _mm256_or_si256(matches(first),matches(second)));
            const auto quiet=_mm256_andnot_si256(special,_mm256_and_si256(empty,normal));
            exceptions|=U64(_pext_u32(~unsigned(_mm256_movemask_epi8(quiet)),0x55555555u))<<i;
            const auto zero=_mm256_sub_epi32(offsets,_mm256_set1_epi32(i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(value+i),zero);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(value+i+8),
                                _mm256_sub_epi32(zero,_mm256_set1_epi32(8)));
        }
        while(exceptions){
            const int k=pop(exceptions);
            value[k]=rank(a[k])*256-k;
        }
    }
#endif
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
    // A fresh promotion threat can require all replies in quiescence.
    // Separate it from the usual stand-pat bucket. Test a cheap superset
    // of runners<1> so the prefetch does not need a sliding-attack scan.
    if((b.pcs(1-b.stm,PAWN)&(b.stm?RANK7:RANK2))&&!h&&
       !b.bb[QUEEN]&&std::popcount(b.occ())<=12) [[unlikely]]
        return b.key^tables::zhm[30];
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
    static constexpr int branches=2;
    Move forecasts[branches]{};
    depth13::Tables quiet13[branches];
    int carried=0;
    const nn::Net& net;
    nn::FrameRefresh refresh;
    Table& tt;
    History& hist;
    ThreatCorrection threatCorr;
    // Use the last two arrivals, irrespective of how those pieces got
    // there. Include the turn in the arrival code. Forget it after this go.
    I16 residuals[16384]{};
    int context(int p) const {
        if(p<2||nodes[p].index<0||nodes[p-1].index<0||nodes[p].board.half>=64)return -1;
        return ((unsigned(nodes[p].index)*1299709u)^
                 (unsigned(nodes[p-1].index)*2654435761u))>>18;
    }
    int predict(int p) const {
        const int c=context(p);
        return (c<0||!config.correction)?0:residuals[c]/256;
    }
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
    prism::Trace trace;
    // The priors only affect which lines to verify and how much clock to use.
    // They never supply alpha, beta, a leaf value or an adjudication.
    struct Advice {
        Move moves[prism::N]{};
        float prob[prism::N]{},flip[prism::N]{};
        int count=0,favorite=0,rival=1;
        float fix=0,spoil=0;
        double originalSoft=0.;
        int index(Move m) const{
            for(int i=0;i<count;i++)if(moves[i]==m)return i;
            return -1;
        }
        int order(Move m,int depth) const {
            if(!count||depth>12)return 0;
            const int j=index(m);
            if(j<0||m==moves[0]||prob[j]<.08f)return 0;
            const float p=prob[j];
            if(2==1){
                if(j==rival&&p>=.18f&&depth<=9)return 215000;
                if(p>=.12f&&depth<=8)return 66000+int(9000*p);
            }else if(2==2){
                if(j==rival&&(p>.24f||flip[j]>.085f)&&depth<=10)return 216000;
            }else if(2==3){
                if(p>=.09f&&depth<=11)return 202000+int(28000*p);
            }
            return 0;
        }
        int change(Move m) const {
            if(!count)return 0;
            const int j=index(m);
            if(j>0&&(prob[j]>.12f||flip[j]>.05f))return -1;
            return 0;
        }
    } advice;
    void consider(const Board& b,const Limits& limits,int score,int legal) {
        if(legal<2||trace.n<2||std::abs(score)>1000||limits.mate||
           !limits.moves.empty()||b.half>=82||budget.cancel.load(std::memory_order_relaxed))return;
        // A new iteration must still be possible. Limits can be combined.
        if(limits.depth&&limits.depth<=5)return;
        auto noNodes=[&](){
            if(!limits.nodes)return false;
            const U64 used=config.threads==1?visited:budget.sharedNodes.load(std::memory_order_relaxed);
            return used>=limits.nodes||limits.nodes-used<2;
        };
        if(noNodes())return;
        if(!limits.infinite&&(budget.dynamic||limits.movetime>=0)){
            const double costFloor=net.guide.shape.d==176?2.3:.8;
            // CrownTime limits a normal single-thread clock to .55*hard.
            const bool crown=budget.dynamic&&config.threads==1&&!limits.mtg&&!limits.nodes&&!limits.depth;
            const double deadline=crown?.55*budget.hard:budget.hard;
            if(deadline-budget.elapsed()<costFloor||
               (budget.dynamic&&budget.soft<costFloor))return;
        }
        prism::Snapshot snap{};
        trace.encode(b,snap,advice.moves);
        spark04::append(net,b,snap,advice.moves);
        alignas(64) float y[prism::N][2]{};
        alignas(64) float context[128*16];
        net.guide.run(snap,y,context);
        // A stop or a helper may have exhausted the budget during inference.
        if(budget.cancel.load(std::memory_order_relaxed)||noNodes()||
           (!limits.infinite&&(budget.dynamic||limits.movetime>=0)&&budget.elapsed()>=budget.hard))return;
        const int n=snap.count;
        float max=-1.e35f;
        for(int j=0;j<n;++j)if(y[j][0]>max){max=y[j][0];advice.favorite=j;}
        float sum=0;
        for(int j=0;j<n;++j){
            sum+=advice.prob[j]=std::exp(y[j][0]-max);

            if(j>=1&&y[j][0]>y[advice.rival][0])advice.rival=j;
        }
        for(int j=0;j<n;++j)advice.prob[j]/=sum;
        // A single, normalized budget of possible corrections. The
        // alternative-specific part disappears once the leader changes.
        const auto v=wild01::decode(y,n);
        for(int j=0;j<n;++j)advice.flip[j]=j==0?v.fix+v.spoil:v.aim[j];
        advice.fix=v.fix;advice.spoil=v.spoil;
        // A close candidate receiving the most correction mass can take
        // priority over the runner-up by raw move probability.
        for(int j=1;j<n;++j)if(advice.prob[j]+.60f*v.aim[j]>
            advice.prob[advice.rival]+.60f*v.aim[advice.rival])advice.rival=j;
        advice.count=n;
        // Only the two quiet tables are consumed by this search. Skip
        // projecting the separate 1,024-way plan for each selected move.
        if(net.quiet13.count()){
            auto give=[&](int j){
                forecasts[carried]=advice.moves[j];
                net.quiet13.generate(context+j*net.guide.shape.d,quiet13[carried]);
                ++carried;
            };
            give(0);
            if(branches>=2&&advice.prob[advice.rival]>=.04f)give(advice.rival);
        }
        if(budget.dynamic&&config.threads==1&&!limits.mtg&&!limits.nodes&&!limits.depth){
            advice.originalSoft=budget.soft;
            // Spend more where additional calculations have a positive
            // expected yield, less where a change is likely to lose ground.
            const float yield=v.gain()+.18f*(v.fix+v.spoil)-.074f;
            const double factor=std::clamp(1.+2.65*yield,.72,1.52);
            budget.soft*=factor;
        }
        if(limits.nodes&&send) {
            std::ostringstream s;
            s<<"info string prism "<<n<<" lead "<<advice.moves[0].uci()<<" alternative "<<advice.moves[advice.rival].uci()
             <<" policy "<<advice.prob[advice.rival]<<" fix "<<v.fix<<" spoil "<<v.spoil<<" aim "<<v.aim[advice.rival];
            send(s.str());
        }
    }

    // Independent of the root, worker and game. Keep the same rounding and zero row.
    inline static const auto reductions=[]{
        std::array<std::array<int,64>,64> r{};
        for(int d=1;d<64;d++)for(int n=1;n<64;n++)r[d][n]=int(.18+std::log(double(d))*std::log(double(n))/2.1);
        return r;
    }();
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
        // Even two minimum-length cycles need seven prior reversible plies.
        if(b.half<7||a.since_pass<=p||b.half<=p||past.empty())return {};
        // Crown 26. The first occurrence can be in the game and the second
        // in our line, including the root. A quiet return is then a real
        // third occurrence. Match placement, history and the full legal key.
        const int n=std::min(int(past.size()),int(b.half)-p);
        for(int q=p-3;q>=std::max(0,4-n);q-=2){
            const auto& target=nodes[q].board;
            if(target.by[1-us]!=b.by[1-us])continue;
            U64 src=b.by[us]&~target.by[us],dst=target.by[us]&~b.by[us];
            if(!std::has_single_bit(src)||!std::has_single_bit(dst))continue;
            int s=std::countr_zero(src),t=std::countr_zero(dst),pc=b.at[s];
            Move m(s,t);
            if(m==excluded||type(pc)==PAWN||!(attacks(pc,s,b.occ())&dst))continue;
            for(int j=std::max(4-q,2-(q&1));j<=n;j+=2){
                if(past[past.size()-j]!=target.key)continue;
                Board next=b;
                if(next.play(m)&&next.key==target.key)return m;
                break;
            }
        }
        const auto& old=claimKeys[p&1];
        if(old.empty()||b.half<p+5)return {};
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
        if(fortress::minors(b)){
            auto result=fortress::resolve(b);
            value=result.sign>0?MATE-p-1:result.sign<0?-MATE+p:0;
            if(result.move){
                auto& node=nodes[p];
                node.best=node.line[0]=result.move;node.length=1;
            }
            return true;
        }
        if(b.bb[PAWN]&&!b.rooks()&&!b.bb[KNIGHT]&&
           (heldCorner(b)>=0||sealedPawns(b)||(b.bb[BISHOP]&&fortress::route(b)>0))){
            value=0;return true;
        }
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
        if(!p){net.reset(a.board,a.snap);a.maps.reset(a.board);}
        else {
            int q=p-1;
            // A pass never changes either frame. If the last arrival
            // is captured after a quiet move, remove it directly from
            // its old square. This also covers en passant. Earlier
            // captures require the complete endpoint comparison.
            const Changes* delta=&a.changes;
            Changes joined;
            bool direct=true;
            if(q&&!nodes[q].valid){
                const auto& last=nodes[q].changes;
                if(!last.sub[0].pc)--q;
                else if(a.changes.sub[1].pc&&a.changes.sub[1].sq==last.add[0].sq){
                    --q;
                    if(!last.sub[1].pc&&!last.add[1].pc){
                        joined=a.changes;
                        joined.sub[1]=last.sub[0];
                        delta=&joined;
                    }else direct=false;
                }
            }
            if(!nodes[q].valid)ensure(q);
            const auto& before=nodes[q];
            refresh.step(before.board,a.board,before.snap,a.snap,net.frame.data(),
                         *delta,before.maps,a.maps,direct);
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
        to.valid=false;to.firstQuiet=false;to.prior=m;to.index=moveid(parent.board,m);to.since_pass=parent.since_pass+1;
        to.hint=Move();to.eval=NONE;to.best=Move();to.length=0;
        return true;
    }
    void null(int p){
        auto& to=nodes[p+1];
        to.board=nodes[p].board;
        to.board.pass();
        to.knownChecks=0;to.mateThreat=false;to.firstQuiet=false;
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
        return attacked&&(attacked&~attacks(pc,m.from(),b.occ()))&&b.see_ge(m,0);
    }
    // Each pair of helpers explores opposite quiet-move preferences.
    // The pair sums to zero for every move, even in a short move list.
    int jitter(Move m) const {
        U32 x=U32(m.raw)+(U32((worker+1)/2)<<16);
        x*=0x9e3779b9u;
        x=(x^(x>>16))*0x85ebca6bu;
        x^=x>>16;
        const int v=int((U64(x)*1801)>>32)-900;
        return worker&1 ? v : -v;
    }
    // A non-check node can verify an ordinary move in constant time.
    // Promotions, en passant, castling, evasions and the root use the
    // regular generator. Board::play still checks our king.
    static bool quick(const Board& b,Move m){
        if(m.kind()!=NORMAL)return false;
        int s=m.from(),t=m.to(),pc=b.at[s],c=b.stm;
        if(!pc||color(pc)!=c||(b.by[c]&bit(t))||type(b.at[t])==KING)return false;
        if(type(pc)!=PAWN)return attacks(pc,s,b.occ())&bit(t);
        if(rankrel(c,t)==7)return false;
        if(b.at[t])return tables::pawn[c][s]&bit(t);
        const int d=forward(c);
        return (s+d==t) || (rankrel(c,s)==1&&s+2*d==t&&!b.at[s+d]);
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
        auto rank=[&](Move m){
            int val=0;
            if(m==ttmove)val=1000000;
            else if(b.loud(m)){
                int gain=b.gain(m),cost=EXCHANGE[type(b.at[m.from()])];
                int caphist=hist.cap[moveid(b,m)][b.victim(m)];
                const bool price=!Qsearch&&config.response&&depth>=3;
                const int see=price?b.see(m):0;
                // A back-rank capture can be met by a promotion.
                const bool good=price?see>=-40:Qsearch||
                    (gain>=cost&&rankrel(c,m.to())!=0)||b.see_ge(m,-40);
                val=(good?150000:-110000)+gain*18-cost/8+caphist;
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
                if(worker&&p<3)val+=jitter(m);
            }
            if(!p&&!Qsearch&&m!=ttmove){
                int vote=0;
                if(vote)val=std::max(val,vote);
            }
            return val;
        };
#if defined(__AVX2__) && defined(__BMI2__)
        if constexpr(!Qsearch){
            if(p&&!checks&&out.n>=16&&out.n<=64){
                out.staged(b.occ(),ttmove,a.hint,a.kill[0],a.kill[1],rank);
                return;
            }
        }
#endif
        for(auto m:out){
            if(!p&&!budget.limits.moves.empty()&&std::find(budget.limits.moves.begin(),budget.limits.moves.end(),m)==budget.limits.moves.end())continue;
            out.put(emitted++,m,rank(m));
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
        // After a pawn move or capture, a newly opened promotion can
        // demand a quiet block. Do not extend through quiet shuffles.
        const bool resolve=b.half>=98||exactMajor(b)||
            (!b.half&&sprint::runners<1>(b,1-b.stm));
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
            stand=corrected(b,raw(p))+threatCorr.read(a,config.correction).value+predict(p);best=stand;
            a.eval=stand;
            // Blend compatible bounds before recalculating tactical replies.
            if(beta==alpha+1&&hit.bound&&b.half<90&&std::abs(hit.score)<8000&&
               ((hit.score>stand)?bool(hit.bound&LOWER):bool(hit.bound&UPPER))){
                stand=best=hit.score;
            }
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
        // Consider a safe quiet push to the seventh after the captures.
        // The next node will search all legal replies via resolve.
        if(!checks&&!resolve){
            for(U64 runs=sprint::runners<2>(b,b.stm);runs;){
                const int s=pop(runs);
                Move m(s,s+forward(b.stm));
                if(b.see_ge(m,0))todo.add(m,-200000);
            }
        }
        int legal=0;
        for(int i=0;i<todo.n;i++){
            Move m=todo.take(i);
            if(!checks&&!resolve&&!m.promotion()&&m!=hit.move&&std::abs(alpha)<MATE_BOUND&&b.capture(m)){
                const int gain=b.gain(m),slack=alpha-stand;
                if((velocityPolicy&SCOUT)&&beta==alpha+1&&b.half<80&&std::abs(stand)<8000&&a.prior&&m.to()!=a.prior.to()){
                    if(legal>=2 && gain<EXCHANGE[ROOK] && !b.see_ge(m,slack+1))continue;
                    const int fixed=stand+gain+74;
                    if(fixed<alpha){best=std::max(best,fixed);continue;}
                    if(slack>85 && !b.see_ge(m,slack-85)){best=std::max(best,stand+85);continue;}
                }
                if(gain+115<slack){best=std::max(best,stand+gain+115);continue;}
                const int margin=std::max(-45,slack-120);
                if((gain-EXCHANGE[type(b.at[m.from()])]<margin||rankrel(b.stm,m.to())==0)
                   &&!b.see_ge(m,margin))continue;
                if(legal>=3&&b.half<80&&beta==alpha+1&&m.to()!=a.prior.to()&&
                   gain<EXCHANGE[ROOK]&&!b.see_ge(m,1))continue;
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
    int search(int p,int depth,int alpha,int beta,bool cut,bool may_pass,int extensions,Move excluded={},int quietReduction=0){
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
            if(hit.move&&hit.score>=beta&&!b.loud(hit.move)&&depth>=3&&
               quick(b,hit.move)){
                train_move(p,hit.move,std::min(740,104*depth));
                // A parent's best is assigned only after its child returns.
                // Penalize the refuted first quiet explicitly marked on entry.
                if(p>=1&&a.firstQuiet)
                    train_move(p-1,a.prior,-std::min(520,65*depth));
            }
            a.best=hit.move;return hit.score;
        }
        U64 checks=a.knownChecks==~U64(0)?b.checkers():a.knownChecks;
        nn::Pair v{0,0};
        int ev=NONE,tempo=0;
        ThreatCorrection::Event threatEvent;
        if(!checks){
            threatEvent=threatCorr.read(a,config.correction);
            v=raw(p);ev=corrected(b,v)+threatEvent.value+predict(p);
            tempo=config.initiative?std::clamp(v.tempo()-15,0,180):0;
        }
        a.eval=ev;
        if((velocityPolicy&PRIOR)&&!root&&!excluded&&!checks&&p>0&&a.prior.kind()==NORMAL&&
            a.index>=0&&!a.changes.sub[1].pc&&nodes[p-1].eval!=NONE&&std::abs(ev)<1500&&std::abs(nodes[p-1].eval)<1500){
            const int swing=ev+nodes[p-1].eval;
            int n=std::clamp(7*(8-swing),-460,500);
            History::add(hist.move[b.stm^1][a.prior.raw&4095],n);
        }
        bool improving=!checks&&p>=2&&nodes[p-2].eval!=NONE&&ev>nodes[p-2].eval;
        if(!pv&&!checks&&!excluded&&!a.mateThreat&&b.half<98&&std::abs(beta)<10000){
            // Crown 09. Extra protection on expected fail-low nodes and
            // when the opponent's raw score after a pass beats the window.
            const bool passRisk=config.initiative&&v.other+beta>96;
            if(depth<=7){
                const bool disputed=(hit.bound&UPPER)&&hit.depth>=depth-2&&hit.score<beta;
                const bool secure=(velocityPolicy&TRUST)&&!disputed;
                int margin=(secure?68:82)*depth-40*int(improving)+tempo
                    +(cut?-30*(depth-1):80)+int(passRisk&&depth==1)*56;
                // A lead supported by both raw turns is less dependent on
                // finding one move. At the frontier, protect disputed leads
                // instead. Never discount a recent conflicting upper bound.
                if(cut&&may_pass&&!root&&a.prior&&config.initiative&&ev>beta&&b.half<80){
                    const int spare=std::min(v.now,-v.other)-beta;
                    if(disputed)
                        margin+=std::min(96,beta-hit.score);
                    else if(depth==1)
                        margin+=std::clamp(-spare,0,24);
                    else if(spare>0&&(b.by[b.stm]&~(b.bb[PAWN]|b.bb[KING]))){
                        // If the opponent's preceding position was already
                        // below its window, the lead predates the last move.
                        const bool held=nodes[p-1].eval < -beta;
                        margin-=std::min(24*depth,spare+int(held)*12*depth);
                    }
                }
                if(ev-beta>=margin)return b.stalemate()?0:(2*ev+beta)/3;
            }
            // A recent lower bound already supplies a reduced-depth proof.
            // Increase the reserve for shorter searches and quiet moves.
            if(cut&&may_pass&&depth>=4&&depth<=10&&b.half<90&&hit.move&&
               hit.depth>=std::max(2,depth-3)&&(hit.bound&LOWER)&&
               hit.score>=beta+104&&hit.score<10000){
                const int reserve=104+24*(depth-1-hit.depth)
                    +(b.loud(hit.move)?0:56+40*int(ev<beta));
                if(hit.score>=beta+reserve){
                    a.best=hit.move;
                    return beta+std::min(192,(hit.score-beta-reserve)/2);
                }
            }
            if(depth<=3&&ev+((velocityPolicy&TRUST)&&cut?115:160)*depth+tempo+30<alpha){
                int q=quiesce(p,alpha,beta);
                if(stopped||q<=alpha)return q;
                // A full-reply quiescence probe clears the same ply's eval.
                a.best={};a.length=0;a.eval=ev;
            }
            if(depth>=((velocityPolicy&PROOF)?4:5)&&cut&&may_pass&&b.half<80&&ev+200>=beta&&
               !(hit.depth>=depth-3&&(hit.bound&UPPER)&&hit.score<beta+136)){
                // A lower bound from a winning capture is useful if it can
                // survive both the forcing sequence and the best free reply.
                const int high=beta+((velocityPolicy&PROOF)?135:172)-34*int(improving);
                Order probe;order<true>(p,probe,ttmove,0,0);
                int calls=0;
                for(int j=0;j<probe.n&&calls<3;j++){
                    Move m=probe.take(j);
                    if(!b.see_ge(m,high-ev-64)||!make(p,m))continue;
                    ++calls;
                    nodes[p+1].mateThreat=false;
                    int q=-quiesce(p+1,-high,1-high);
                    if(stopped)return 0;
                    if(q<high)continue;
                    int sc=((velocityPolicy&PROOF)&&depth==4)?q:-search(p+1,depth-4,-high,1-high,false,true,extensions);
                    if(stopped)return 0;
                    if(sc>=high&&std::abs(sc)<10000){
                        a.best=m;
                        tt.store(key,p,depth-3,sc,LOWER,m);
                        return sc-(high-beta);
                    }
                }
            }
            if(may_pass&&b.half<90&&depth>=3&&ev>=beta+tempo/3&&
               (!passRisk||depth>=9)&&
               (b.by[b.stm]&~(b.bb[PAWN]|b.bb[KING]))&&a.since_pass>0&&
               (hit.bound!=UPPER||hit.score>=beta||hit.depth<depth-2)){
                if(b.stalemate())return 0;
                null(p);
                int r=3+depth/4+std::min(3,(ev-beta)/165)+int((velocityPolicy&TRUST)&&cut&&depth>=5&&!passRisk);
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
        if(!root&&!excluded&&!ttmove&&!checks&&((pv&&depth>=4)||(cut&&depth>=4)))--depth;
        // spark09. Extend the missing-hash reduction down to two plies
        // on shallow cut scouts after ordinary quiet moves. Only charge
        // the depth searched, preserving all normal parent re-searches.
        else if(depth>=2&&depth<=3&&cut&&!pv&&may_pass&&p>=3&&!ttmove&&
                !checks&&!excluded&&!cycle&&!a.mateThreat&&a.index>=0&&
                a.prior.kind()==NORMAL&&!a.changes.sub[1].pc&&b.half<64&&
                std::abs(beta)<8000&&!budget.limits.mate&&std::popcount(b.occ())>6)
            --depth;
        // A late quiet can have lost several plies before this reply,
        // including a second reduction for a missing hash move. Reassess
        // it once using both evaluations already computed on the child.
        // Here beta is the negative of the mover's original alpha.
        if(quietReduction&&config.initiative&&!checks&&!cycle&&b.half<72&&
           !budget.limits.mate&&std::abs(beta)<1800&&std::popcount(b.occ())>6){
            const int reply=ev-beta, threat=v.other+beta;
            if(quietReduction>=2&&depth<=3&&reply>=-24&&reply<=32&&threat>=48)
                ++depth;
            else if(depth>=2&&reply>=64&&threat<=-24&&
                    (ttmove||depth>=3)&&!((hit.bound&UPPER)&&hit.score<beta))
                --depth;
        }
        int special=0;
        // A deep lower bound close to beta already supports one cutoff.
        // At an expected cut node challenge the *second* move at beta,
        // even when subtracting the singular margin would put it below.
        const bool challenge=depth>=5&&!pv&&cut&&may_pass&&!checks&&
            hit.depth>=depth-1&&hit.score>=beta&&a.since_pass>=p&&
            b.half<80&&!budget.limits.mate;
        const bool early=depth==5&&challenge&&extensions<3&&!(velocityPolicy&PROOF);
        if((early||depth>=((velocityPolicy&PROOF)?5:6))&&config.singular&&!root&&!excluded&&!cycle&&ttmove&&extensions<10&&
           (hit.bound&LOWER)&&hit.depth>=depth-3&&std::abs(hit.score)<10000&&
           b.half<90&&!a.mateThreat&&(pv||(std::abs(beta)<10000&&hit.score>=beta-4*depth))&&
           (!checks||(!pv&&hit.score>=beta+2*depth))){
            const int merit=hit.score-((velocityPolicy&PROOF)?3:2)*depth;
            const int target=challenge?beta:pv?merit:std::min(beta,merit);
            int verify=search(p,(depth-1)/2,target-1,target,true,false,extensions,ttmove);
            const bool alternative=bool(a.best);
            a.best={};a.length=0;a.eval=ev;
            if(stopped)return 0;
            if(verify<target){
                // A failed beta challenge gives an upper bound. In the gap
                // between merit and beta it justifies neither extension nor
                // reduction. No legal alternative gives target-1 by design.
                const int threshold=std::min(merit,target);
                if(early){
                    // A two-ply scout can earn one ply only on a wide gap.
                    special=int(!alternative||verify<threshold-55);
                }else if(!checks&&(!alternative||verify<threshold))
                    special=1+int(!pv&&verify<threshold-55&&extensions<6&&hit.depth>=depth-2);
            }else if(!pv&&target==beta)return beta;
            else if(!pv&&!checks&&(hit.score>=beta||(cut&&hit.score>=beta-2*depth)))special=-1;
        }
        Order moves;
        const bool deferred=ttmove&&!root&&!pv&&!checks&&!excluded&&quick(b,ttmove);
        if(deferred)moves.add(ttmove,1000000);
        else order<false>(p,moves,ttmove,checks,depth);
        nodes[p+1].kill[0]=nodes[p+1].kill[1]=Move{};
        nodes[p+1].siblingCutoffs=0;
        Witness witness;
        Moves attempted;
        int played=0,quiet_tried=0,best=-INF;
        // The zero score marks an ordinary quiet. Defer its history and
        // geometry until captures, the hash move and killers fail to cut.
        bool pendingCover=!checks;
        const bool quietSweep=(velocityPolicy&SWEEP)&&!pv&&!excluded&&!checks&&!a.mateThreat&&std::abs(alpha)<8000&&b.half<80;
        const int qlim=quietSweep?(3+depth*depth*3/4)/(improving?1:2):(3+depth*depth)/(improving?1:2);
        CheckMap checksAfter;
        bool canTrim=depth<=2&&!root&&!pv&&!checks&&!excluded&&b.half<98;
        for(int i=0;i<moves.n||(deferred&&i==1);i++){
            if(deferred&&i==1){
                moves.n=0;
                order<false>(p,moves,ttmove,checks,depth);
                if(!moves.n||moves.take(0)!=ttmove)throw std::logic_error("table move absent from generated list");
                if(moves.n==1)break;
            }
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
                // The exact first move identifies the D5 branch. Reject null
                // lines, exclusion probes and mate threats before selecting a table.
                const crown15::Table* prior13=&crown15::learned;
                if(p>=1&&p<=5&&carried&&net.quiet13.count()&&!excluded&&
                   !a.mateThreat&&a.since_pass>=p&&b.half<82&&std::abs(alpha)<=9000){
                    for(int j=0;j<carried;++j)if(nodes[1].prior==forecasts[j]){
                        prior13=&quiet13[j].side[p&1]; break;
                    }
                }
                for(int j=i;j<moves.n;j++){
                    Move q=moves.a[j];
                    if(moves.score(j)||b.loud(q))continue;
                    int idm=moveid(b,q);
                    int x=primary[q.raw&4095]*2+last[idm]+second[idm]+fourth[idm]/2+(counter==q?9000:0);
                    x+=24*crown15::score(pressure,b,q,*prior13);
                    if(!p){
                        const auto worked=root_effort[q.raw&4095];
                        if(worked)x+=int(std::bit_width(worked))*620;
                    }
                    if(worker&&p<3)x+=jitter(q);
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
                    int predicted=depth;
                    if(quietSweep&&depth>=3&&!rescue&&m!=a.hint){
                        const int lmr=reductions[std::min(63,depth)][std::min(63,played+1)];
                        predicted=std::clamp(depth-lmr-int(cut)+std::clamp(history/5900,-1,1),1,depth);
                    }
                    skip=(!pv&&depth<=7&&quiet_tried>=qlim&&!rescue)
                        ||(predicted<=5&&ev+95+95*predicted+history/125+tempo<alpha&&!rescue)
                        ||(!pv&&predicted<=4&&history<-2500*predicted)
                        ||(predicted<=5&&!rescue&&!b.see_ge(m,-67*predicted));
                }else skip=depth<=5&&!m.promotion()&&!b.see_ge(m,-80*depth);
            }
            // During an exclusion probe, retain at least depth+3 legal
            // quiet replies. Still test captures, checks, killers, rescues
            // and threats. A missed quiet can cause a needless extension,
            // never a fabricated second cutoff.
            if(excluded&&!checks&&!loud&&!priority&&!rescue&&depth<=4&&
               quiet_tried>=depth+3&&best>-MATE_BOUND&&!freshThreat(b,m))skip=true;
            if(skip&&!checksAfter.possible(b,m))continue;
            if(!make(p,m))continue;
            auto& child=nodes[p+1];
            child.knownChecks=child.board.checkers();
            bool check=child.knownChecks!=0;
            if(skip&&!check)continue;
            const U64 initial=visited;
            // The opponent could be mated immediately after a pass. Keep
            // the first reply at normal search depth and verify defenses.
            child.firstQuiet=!played&&!loud&&!excluded;
            child.mateThreat=root&&!check&&mate_threat(child.board);
            if(special<0&&m==ttmove&&check)special=0;
            int ext=m==ttmove?special:0;
            if(!ext&&child.mateThreat)ext=1;
            if(!ext&&checks&&extensions<9&&(played==0||depth<=4)){
                if(!(velocityPolicy&EVADE)||pv||moves.n<=2||a.mateThreat||
                   (played==0&&(depth<=2||check||m==ttmove)))ext=1;
            }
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
                if(depth>=3&&played>1+int(pv)+int(root)&&!check&&!checks&&!child.mateThreat&&d>1){
                    int r=reductions[std::min(63,depth)][std::min(63,played)];
                    const int orderSignal=moves.score(i);
                    // The preceding plan and its reply need not use the same
                    // reduction. For a quiet, combine their window slack and
                    // the empirical move prior from the delayed ordering pass.
                    int u=history;
                    if(!loud&&!priority&&m!=a.hint){
                        u=(history+orderSignal)/2;
                        if(played>=4&&!rescue&&u<-3600&&orderSignal<-4800)r++;
                        if(!pv&&depth>=4&&cut&&ev+tempo+65<alpha&&u<2200&&played>=3)r++;
                    }
                    r+=int(cut)+int(!improving)-int(pv)-int(priority);
                    if(loud)r-=2+int(moves.value[i]>0);
                    if(played==2&&(!cut||!ttmove||!b.loud(ttmove)))--r;
                    r-=std::clamp(u/(loud?4300:5100),-2,2);
                    if(config.relay&&witness.hits>=2){
                        // Moves rescuing a repeatedly attacked square receive
                        // a full extra ply relative to otherwise similar moves.
                        r+=rescue?-1:int(!pv&&!loud&&witness.hits>=3);
                    }

                    if((velocityPolicy&REFUTE)&&!priority&&!rescue){
                        r+=int(child.siblingCutoffs>=3&&!loud);
                        r-=int(!loud&&a.hint&&m==a.hint);
                        if(played>=4&&!loud&&nodes[p].index>=0&&hist.cont[nodes[p].index][moveid(b,m)]>3100)r--;
                    }
                    if((velocityPolicy&PATH)&&!root){
                        if((hit.bound==EXACT&&hit.depth>=depth-3)||(!cut&&ttmove&&hit.score>alpha))--r;
                        else if(!pv&&cut&&!loud&&played>=3&&ttmove&&b.loud(ttmove)&&u<2100)++r;
                    }
                    if((velocityPolicy&CROSS)&&!pv&&!loud&&!rescue&&!priority){
                        if((cut&&played>=4&&u<3000)||(!improving&&played>=6&&u<0))++r;
                        if(u>6500&&played<7)--r;
                    }
                    reduce=std::clamp(r,0,d-1);
                    if(reduce&&!loud&&freshThreat(b,m))--reduce;
                }
                const int scoutReduction=reduce&&!loud&&!priority&&!rescue&&!excluded&&
                    !a.mateThreat&&m!=a.hint&&m.kind()==NORMAL ? reduce : 0;
                score=-search(p+1,d-reduce,-alpha-1,-alpha,true,true,ex,{},scoutReduction);
                if(root&&depth==5&&!worker)trace.scout(reduce,score,alpha);
                if(!stopped&&reduce&&score>alpha){
                    int recheck=d;
                    if(!pv&&!loud&&depth>=5&&!excluded&&best>-MATE_BOUND){
                        if(score>best+72+4*d&&extensions<8)++recheck;
                        else if(reduce>1&&score<best+12&&recheck>=3)--recheck;
                    }
                    if((velocityPolicy&REFUTE)&&d>=3&&!loud&&!excluded&&best>-MATE_BOUND){
                        if(reduce>1&&score<best+32&&d>=4)recheck=d-1;
                        else if(score>best+58+3*d&&extensions<8&&recheck<=d)recheck=d+1;
                    }
                    score=-search(p+1,recheck,-alpha-1,-alpha,!cut,true,ex+int(recheck>d));
                    if((velocityPolicy&REFUTE)&&!loud&&!stopped&&!excluded){
                        int bonus=std::min(900,90*depth);
                        train_move(p,m,score>alpha?bonus:-bonus/2);
                    }
                }
                if(!stopped&&pv&&score>alpha&&score<beta){
                    if(root&&depth==5&&!worker)trace.full=true;
                    score=-search(p+1,d,-beta,-alpha,false,true,ex);
                }
            }
            if(stopped)return 0;
            if(root){
                root_effort[m.raw&4095]+=visited-initial;
                if(depth<=5&&!worker)trace.put(depth,m,score,played,visited-initial,history,moves.score(i),check,
                    alpha,beta,child.eval,child.eval!=NONE,child.best);
            }
            if(config.relay&&score<=alpha&&depth>=3&&child.best){
                witness.learn(b,child.best);
                if(!root&&!pv&&played>=2&&witness.hits==2){
                    for(int t=i+1;t<moves.n;t++){
                        Move check=moves.a[t];
                        if(!b.loud(check)&&witness.removes(check)&&!pendingCover)
                            moves.put(t,check,moves.score(t)+4300);
                    }
                }
            }
            if(score>best){
                best=score;a.best=m;
                if(score>alpha){
                    alpha=score;a.append(m,child);
                    if(root)root_score=score;
                    if(alpha>=beta){
                        if(!excluded)reward(p,m,attempted,depth,score-beta);
                        if((velocityPolicy&REFUTE)&&!excluded)++a.siblingCutoffs;
                        break;
                    }
                }
            }
        }
        if(!played)return excluded?orig:checks?-MATE+p:0;
        if(excluded||(cycle&&a.best==cycle))return best;
        // Exact leaders propagate an ordering vote. For a failed lower
        // bound, reward the prior quiet only when it was not a free check.
        if(a.best&&best<beta&&depth>=2&&std::abs(best)<10000){
            if(best>orig&&!b.loud(a.best)){
                train_move(p,a.best,std::min(1840,70*depth+10*depth*depth));
            }else if(best<=orig&&p>=1&&a.index>=0&&a.prior.kind()==NORMAL&&
                     !a.changes.sub[1].pc&&!checks&&cut&&ev>=orig-60){
                train_move(p-1,a.prior,std::min(910,43*depth+5*depth*depth));
            }
        }
        // A shortened hash move cannot establish a full-depth bound,
        // unless a different move proves the cutoff on its own.
        if(special<0&&(best<beta||a.best==ttmove))depth+=special;
        const int bound=best>=beta?LOWER:best>orig?EXACT:UPPER;
        if(!root||budget.limits.moves.empty())tt.store(key,p,depth,best,bound,a.best);
        if(config.correction&&!root&&!checks&&a.best&&!b.loud(a.best)&&std::abs(best)<2000&&
           (bound==EXACT||(bound==UPPER&&best<ev)||(bound==LOWER&&best>ev)))
        {
            hist.learn(b,depth,best-v.now);
            threatCorr.update(threatEvent,depth,best-ev);
            const int c=context(p);
            if(c>=0){
                auto& w=residuals[c];
                int x=std::clamp(best-ev+predict(p),-108,108);
                w=I16(w+(128*x-w)*std::min(depth+1,8)/24);
            }
        }
        return best;
    }
    // Third occurrence after a legal root move is a real option, even if a
    // depth-one search is interrupted. Never give that status to a twofold.
    Move reserveDraw(const Board& b,const Moves& legal) const {
        if(b.half<7||past.size()<7||claimKeys[0].empty())return {};
        for(Move m:legal){
            Board child=b;
            if(!child.play(m)||!child.half)continue;
            if(std::count(past.end()-std::min(past.size(),size_t(b.half)),past.end(),child.key)>=2
               &&(!child.check()||child.has_move()))return m;
        }
        return {};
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
        // Long histories remember refutations from a position which no
        // longer exists. Age the general prior faster than exact replies.
        if(!past.empty()){
            for(auto& row:hist.move)for(auto& x:row)x=(x*5)/8;
            for(auto& row:hist.cap)for(auto& x:row)x=(x*7)/8;
            for(auto& row:hist.cont)for(auto& x:row)x=(x*7)/8;
        }
        nodes[0].board=b;nodes[0].since_pass=100+pastsafe();
        collectClaims(b);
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
        if(std::has_single_bit(b.by[b.stm])&&b.bb[PAWN]&&b.bb[BISHOP]){
            if(Move safe=fortress::toward(b,legal)){
                r.move=safe;r.line={safe};r.value=0;r.depth=1;
                if(enter(0))r.nodes=visited;
                report(r);return r;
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
        CrownTime crownTime;
        const Move certainDraw=reserveDraw(b,legal);
        if(certainDraw){r.move=certainDraw;r.line={certainDraw};}
        int stable=0;
        int maxdepth=g.depth?std::min(g.depth,PLY_LIMIT-2):PLY_LIMIT-2;
        for(int depth=1;depth<=maxdepth;depth++){
            if(worker&&depth>3&&depth<maxdepth&&(depth+worker)%5==0)continue;
            sel=0;
            int span=depth>=5?((velocityPolicy&PACE)?13:24):INF;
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
                    if((!certainDraw||partial.value>0)&&partial.move&&partial.move!=r.move&&r.value<MATE_BOUND&&partial.value>-MATE_BOUND){
                        partial.depth=depth;partial.seldepth=sel;
                        r=std::move(partial);
                        report(r,true);
                    }
                    break;
                }
                if(score<=alpha){
                    partial.move={};
                    if((velocityPolicy&PACE)&&beta<MATE_BOUND)beta=(alpha+beta+1)/2;
                    alpha=std::max(-INF,score-span);
                }
                else if(score>=beta){beta=std::min(INF,score+span);if(a.best)root_first=a.best;}
                else break;
                span=std::min(INF,span+((velocityPolicy&PACE)?std::max(8,span/2):span));
            }
            if(stopped)break;
            if(!a.best)break;
            stable=r.move==a.best?stable+1:0;
            const int wobble=std::abs(score-r.value);
            // A new leader hasn't defended its first place at any deeper
            // iteration. Also check if a familiar move faces a new reply.
            double adjust=1.;
            if(budget.dynamic && depth>=4 && legal.n>=8 && std::abs(score)<=260){
                const bool reply=stable && a.length>=2 && r.line.size()>=2 && r.line[1]!=a.line[1];
                adjust=!stable ? 1.28 : reply ? 1.02 : .87;
                if(r.value-score>=12)adjust*=1.12;
                else if(score-r.value>=12)adjust*=.92;
            }
            // A stable main line can mask disagreement on another branch.
            // Ask helpers at similar depth whether they have independently
            // switched their first move. Only change the soft time target.
            if(budget.dynamic && !g.mtg && !g.depth && !g.nodes && !g.mate && config.threads>=4){
                if(worker)budget.vote[worker].pv.store((U32(depth)<<16)|a.best.raw,std::memory_order_relaxed);
                else if(depth>=8 && legal.n>=2 && std::abs(score)<=500){
                    int different=0,live=0;
                    for(int i=1;i<config.threads;i++){
                        U32 x=budget.vote[i].pv.load(std::memory_order_relaxed);
                        if(int(x>>16)<depth-2)continue;
                        ++live;
                        different+=int(U16(x)!=a.best.raw);
                    }
                    if(live>=3){
                        // More than half disagree: revisit a possibly stale choice.
                        // Reduce the budget only when all agree on a stable line.
                        if(2*different>live)adjust=std::max(adjust,1.35);
                        else if(3*different>=live)adjust=std::max(adjust,1.10);
                        else if(!different&&stable>=4&&wobble<=10)adjust*=.93;
#ifdef CM_AUDIT_VOTES
                        if(send)send("info string panel "+std::to_string(depth)+" "+a.best.uci()+" "+
                            std::to_string(live)+" "+std::to_string(different)+" "+std::to_string(adjust));
#endif
                    }
                }
            }
            if(!worker&&depth<=5){
                trace.complete(depth,a.best,score);
                if(depth==5){
                    consider(b,g,score,legal.n);
                }
            }
            if(!worker&&advice.count&&depth>5&&(a.best!=advice.moves[0]||depth>=12)){
                if(advice.originalSoft>0.)budget.soft=advice.originalSoft;
                advice.count=0;
            }
            if(depth>=14)carried=0;
            r.move=root_first=a.best;
            r.line.assign(a.line,a.line+a.length);
            if(r.line.empty())r.line.push_back(r.move);
            r.value=score;r.depth=depth;r.seldepth=sel;
            report(r);
            if(exactMajor(b))break;
            double f=double(root_effort[r.move.raw&4095])/std::max<U64>(visited,1);
            // Only the lead chooses a soft deadline on a normal game clock.
            // Helpers keep populating the shared TT until the lead cancels.
            // enter() still checks cancellation and the hard time on all CPUs.
            const bool help=worker&&budget.dynamic&&!g.nodes&&!g.depth&&!g.mate;
            if(!g.infinite&&((legal.n==1&&depth>=3&&budget.dynamic)||
               (std::abs(score)>=MATE_BOUND&&MATE-std::abs(score)<=depth)||
               (g.mate&&depth>=g.mate*2)||
               (help ? budget.elapsed()>=budget.hard
                     : crownTime.done(budget,config.threads,depth,stable,wobble,f,adjust,legal,r,root_effort,visited))))break;
        }
        r.nodes=visited;r.qnodes=localq;r.evals=evals;
        return r;
    }
};
class Engine {
    std::unique_ptr<std::atomic<U64>[]> sharedEval;
    std::vector<std::unique_ptr<Memory>> mem;
public:
    Table table;
    nn::Net net;
    Config config;
    Engine(){tables::init();clear();}
    void clear(){
        table.clear();
        mem.clear();
        sharedEval.reset();
#if !defined(CM_TEST_SHARED_SINGLE)
        if(config.threads>1)
#endif
            sharedEval=std::make_unique<std::atomic<U64>[]>(EvalCache::sharedCount);
        for(int k=0;k<config.threads;k++){
            mem.push_back(std::make_unique<Memory>());
            mem.back()->cache.shared=sharedEval.get();
        }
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
        if(config.threads==1){
            work(0);
            cancel.store(true,std::memory_order_relaxed);
        }else{
            // Write one exception slot per worker. Join before reading any.
            std::vector<std::exception_ptr> failures(config.threads);
            auto guarded=[&](int i){
                try { work(i); }
                catch(...){
                    failures[i]=std::current_exception();
                    cancel.store(true,std::memory_order_relaxed);
                }
            };
            try{
                for(int i=1;i<config.threads;i++)helpers.emplace_back(guarded,i);
                work(0);
            }catch(...){
                // This covers the lead job and partial thread creation.
                failures[0]=std::current_exception();
            }
            cancel.store(true,std::memory_order_relaxed);
            for(auto& t:helpers)t.join();
            for(auto& error:failures)if(error)std::rethrow_exception(error);
        }
        for(int i=1;i<config.threads;i++){
            r[0].nodes+=r[i].nodes;r[0].qnodes+=r[i].qnodes;r[0].evals+=r[i].evals;
        }
        return r[0];
    }
};
}
