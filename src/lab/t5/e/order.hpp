#pragma once
// T5E capture-only policy. Larger logits rank first. Compute all inputs in cp
// from the mover's perspective. Values P,N,B,R,Q = 100,320,330,500,900.
// cash = victim value + promotion delta. local = cash - best same-square
// recapture SEE (floored at zero). global = cash - maximum such opponent
// SEE across ALL mover-owned non-king pieces after capture, including mover.
// king captured is never a legal input. A moving king's value is zero here.
namespace t5e {
inline double lean(int local, int global, int cash, bool check, bool pawnVictim) {
    return 0.00041635263506734283 * local + 0.004187399843901162 * global
        + 0.7676763989777967 * check - 0.4807701814462171 * (local < cash)
        - 0.9076176952976405 * (local < 0) - 0.6470621140175982 * (local > 0)
        - 0.5908038469099675 * (global < 0) + 0.37700592855685416 * (global > 0)
        - 0.71620022346981 * pawnVictim;
}

// Additional inputs include the final attack set of the moved piece. Count
// friendly targets including own king, enemy targets excluding their king.
// relRank is 0..7 from the mover's home rank. kingDist is Chebyshev distance
// to the opposing king. edge = abs(2*file-7) + abs(2*rank-7) using 0..7.
inline double order(int local, int global, int cash, int moverValue, bool check,
                    int relRank, int kingDist, int enemyTargets, int friendlyTargets,
                    int edge, bool queenVictim, bool pawnVictim) {
    return 0.00040706681504898765 * local - 0.0007729714491156942 * cash
        - 0.0001553251615728307 * moverValue + 0.774090832012401 * check
        - 0.520616716020806 * (local < cash) - 0.046833889847081714 * relRank
        - 0.07388921646745183 * kingDist + 0.05030253065821528 * enemyTargets
        + 0.056427231343960126 * friendlyTargets + 0.007140549124742331 * edge
        - 0.7432175929227589 * (local < 0) - 0.5692006363320256 * (local > 0)
        - 0.5117402020935446 * (moverValue == 0) + 0.3226845371938942 * (moverValue == 100)
        + 0.09804656562158333 * (moverValue == 900) + 0.09886144922900426 * queenVictim
        - 0.9984749887657178 * pawnVictim + 0.0042956790515816115 * global
        - 0.653171558497558 * (global < 0) + 0.3123939596009584 * (global > 0);
}
} // namespace t5e
