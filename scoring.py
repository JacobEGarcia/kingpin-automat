"""Standard ten-pin bowling scoring (10 frames, 10th-frame bonus balls)."""


class Game:
    def __init__(self):
        self.rolls = []            # pin counts, in order thrown
        self.over = False

    # ------------------------------------------------------------ recording
    def frame_number(self):
        """1-based frame the NEXT roll belongs to (11 when game over)."""
        f, i, n = 1, 0, len(self.rolls)
        while f < 10:
            if i >= n:
                return f
            if self.rolls[i] == 10:
                i += 1
            else:
                if i + 1 >= n:
                    return f
                i += 2
            f += 1
        return 10 if not self.over else 11

    def pins_standing_before_roll(self):
        """How many pins should be up for the next roll (10 = fresh rack)."""
        if self.over:
            return 10
        f, i, n = 1, 0, len(self.rolls)
        while f < 10:
            if i >= n:
                return 10
            if self.rolls[i] == 10:
                i += 1
            else:
                if i + 1 >= n:
                    return 10 - self.rolls[i]
                i += 2
            f += 1
        # frame 10
        tenth = self.rolls[i:]
        if not tenth:
            return 10
        if len(tenth) == 1:
            return 10 if tenth[0] == 10 else 10 - tenth[0]
        if len(tenth) == 2:
            if tenth[0] == 10:                       # X then bonus ball 1
                return 10 if tenth[1] == 10 else 10 - tenth[1]
            if tenth[0] + tenth[1] == 10:            # spare -> fresh bonus rack
                return 10
        return 10

    def roll(self, pins):
        if self.over:
            return
        self.rolls.append(int(pins))
        self._update_over()

    def _update_over(self):
        f, i, n = 1, 0, len(self.rolls)
        while f < 10 and i < n:
            i += 1 if self.rolls[i] == 10 else 2
            f += 1
        if f < 10 or i > n:                          # mid-frame or not there yet
            self.over = False
            return
        tenth = self.rolls[i:]
        if len(tenth) >= 3:
            self.over = True
        elif len(tenth) == 2:
            self.over = tenth[0] != 10 and tenth[0] + tenth[1] < 10
        else:
            self.over = False

    # ------------------------------------------------------------ scoring
    def score(self):
        total, i = 0, 0
        for _ in range(10):
            if i >= len(self.rolls):
                break
            if self.rolls[i] == 10:
                if i + 2 < len(self.rolls):
                    total += 10 + self.rolls[i + 1] + self.rolls[i + 2]
                i += 1
            elif i + 1 < len(self.rolls):
                pair = self.rolls[i] + self.rolls[i + 1]
                if pair == 10:
                    if i + 2 < len(self.rolls):
                        total += 10 + self.rolls[i + 2]
                else:
                    total += pair
                i += 2
            else:
                break
        return total

    def frame_cells(self):
        """[(sym1, sym2, sym3?), ...] x10 for the HUD scoresheet."""
        cells, i = [], 0
        for f in range(10):
            if f < 9:
                if i >= len(self.rolls):
                    cells.append(("", ""))
                elif self.rolls[i] == 10:
                    cells.append((" ", "X"))
                    i += 1
                elif i + 1 >= len(self.rolls):
                    cells.append((self._sym(self.rolls[i]), ""))
                    i += 1
                else:
                    a, b = self.rolls[i], self.rolls[i + 1]
                    cells.append((self._sym(a), "/" if a + b == 10 else self._sym(b)))
                    i += 2
            else:
                tenth = self.rolls[i:i + 3]
                syms = []
                for k, p in enumerate(tenth):
                    if p == 10:
                        syms.append("X")
                    elif k > 0 and tenth[k - 1] != 10 and tenth[k - 1] + p == 10 \
                            and not (k == 2 and tenth[0] + tenth[1] == 10):
                        syms.append("/")
                    elif k == 2 and tenth[1] != 10 and tenth[1] + p == 10 \
                            and tenth[0] == 10:
                        syms.append("/")
                    else:
                        syms.append(self._sym(p))
                while len(syms) < 3:
                    syms.append("")
                cells.append(tuple(syms))
        return cells

    @staticmethod
    def _sym(p):
        return "-" if p == 0 else str(p)


if __name__ == "__main__":
    g = Game()
    for p in [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10]:
        g.roll(p)
    assert g.score() == 300 and g.over, (g.score(), g.over)
    g = Game()
    for p in [9, 1] * 10 + [9]:
        g.roll(p)
    assert g.score() == 190 and g.over, (g.score(), g.over)
    g = Game()
    for p in [0] * 20:
        g.roll(p)
    assert g.score() == 0 and g.over
    g = Game()
    for p in [8, 1] * 10:
        g.roll(p)
    assert g.score() == 90 and g.over
    print("scoring self-test ok")
