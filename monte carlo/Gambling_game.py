import random

class GamblingGame:
    """
    Binary coin toss game.
    You win if |cumulative_heads - cumulative_tails| == 3.
    Return value: 8 - number_of_tosses_taken  (profit/loss)
    """
    def __init__(self):
        self.serial = 0
        self.cum_head = 0
        self.cum_tail = 0

    def run(self):
        while True:
            self.serial += 1
            random_num = random.randint(0, 1)
            if random_num == 0:
                self.cum_head += 1
            else:
                self.cum_tail += 1
            diff = abs(self.cum_head - self.cum_tail)
            if diff == 3:
                return 8 - self.serial


if __name__ == "__main__":
    runs = 50
    total_rev = 0

    while runs > 0:
        game = GamblingGame()
        total_rev += game.run()
        runs -= 1

    print("Total revenue over 50 games:", total_rev)
    print("Average revenue per game   :", total_rev / 50)
