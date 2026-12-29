#pragma once
#include "board.hpp"

namespace cm::cover {
// A quiet move can abandon a contested square only if it was the sole
// source of friendly cover. All sets below are ordinary geometric attacks.
// The search still checks legality and static exchanges as before.
struct Pressure {
    U64 old[64],danger[7],gain[7];
    int source[64];
    U64 safe,contested,exposed,unsafeSquare[2];
    U64 own,enemy,occ,targets,king,unsafe,defended,twice,loose,fragile,pawns;
    void prepare(const Board& b) {
        const int c=b.stm;
        own=b.by[c]; enemy=b.by[1-c]; occ=b.occ();
        king=enemy&b.bb[KING]; targets=enemy^king;
        pawns=pawn_hits(c,b.pcs(c,PAWN));
        danger[PAWN]=0;
        U64 z=pawn_hits(1-c,b.pcs(1-c,PAWN));
        danger[KNIGHT]=danger[BISHOP]=z;
        for(U64 v=b.pcs(1-c,KNIGHT);v;)z|=tables::knight[pop(v)];
        for(U64 v=b.pcs(1-c,BISHOP);v;)z|=bishop_hits(pop(v),occ);
        danger[ROOK]=z;
        for(U64 v=b.pcs(1-c,ROOK);v;)z|=rook_hits(pop(v),occ);
        danger[QUEEN]=z;
        for(U64 v=b.pcs(1-c,QUEEN);v;){
            int s=pop(v);z|=rook_hits(s,occ)|bishop_hits(s,occ);
        }
        danger[KING]=z;
        unsafe=z|tables::king[b.king(1-c)];
        gain[KING]=0; gain[QUEEN]=king;
        gain[ROOK]=king|(b.bb[QUEEN]&enemy);
        gain[KNIGHT]=gain[BISHOP]=gain[ROOK]|(b.bb[ROOK]&enemy);
        gain[PAWN]=enemy&~b.bb[PAWN];
        safe=~(own|danger[KNIGHT]);
        contested=own&unsafe;
        exposed=targets&~unsafe;
        defended=twice=0;
        auto visit=[&](int p){
            for(U64 all=own&b.bb[p];all;){
                int s=pop(all);
                U64 a=attacks(piece(c,p),s,occ);
                old[s]=a;
                twice|=a&defended;
                defended|=a;
                source[s]=168*bool(bit(s)&danger[p])+22*int(p==KNIGHT)
                    +10*center(s)-9*std::popcount(a&safe);
            }
        };
        visit(PAWN);visit(KNIGHT);visit(BISHOP);visit(ROOK);visit(QUEEN);visit(KING);
        loose=contested&~defended;
        fragile=contested&defended&~twice;
        unsafeSquare[0]=unsafe&~twice;
        unsafeSquare[1]=unsafe&~defended;
    }
    static int center(int sq){
        static constexpr int distance[8]={4,3,2,1,1,2,3,4};
        return distance[fileof(sq)]+distance[rankof(sq)]-1;
    }
    int score(const Board& b,Move m) const {
        int s=m.from(),t=m.to(),pc=b.at[s],p=type(pc);
        U64 f=bit(s),g=bit(t),a=attacks(pc,t,occ^f),before=old[s];
        U64 add=a&~before;
        return source[s]+212*int(m.kind()==CASTLE)-266*bool(g&danger[p])
            +80*bool(f&loose)-161*bool(g&unsafeSquare[p==PAWN])
            +81*bool(add&loose)+41*bool(add&contested)-83*bool(fragile&before&~a)
            +38*bool(add&targets)+86*bool(add&gain[p])+32*bool(add&exposed)
            -10*center(t)+124*int(p==PAWN&&rankrel(b.stm,t)>=5)
            +9*std::popcount(a&safe)+20*bool(g&pawns);
    }
};
}
