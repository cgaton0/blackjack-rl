def baseline_policy(obs):
    """
    Heuristic baseline policy for Blackjack.
    Based on Sutton & Barto (Reinforcement Learning, Chapter 5).

    Parameters
    ----------
    obs : tuple
        (player_sum, dealer_showing, usable_ace)

    Returns
    -------
    action : int
        1 = HIT, 0 = STICK
    """
    player_sum, dealer_card, usable_ace = obs

    # Soft hand
    if usable_ace:
        if player_sum <= 17:
            return 1  # HIT
        elif player_sum == 18 and dealer_card in [1, 9, 10]:
            return 1  # HIT
        else:
            return 0  # STICK

    # Hard hand
    else:
        if player_sum <= 11:
            return 1  # HIT
        elif player_sum <= 12 and dealer_card in [2, 3]:
            return 1  # HIT
        elif player_sum <= 16 and dealer_card in [1, 7, 8, 9, 10]:
            return 1  # HIT
        else:
            return 0  # STICK
