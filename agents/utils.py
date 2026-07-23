def get_idx(obs):
    """
    Convert Blackjack observation into array indices.

    Parameters
    ----------
    obs : tuple
        (player_sum, dealer_showing, usable_ace)

    Returns
    -------
    tuple
        (player_sum_idx, dealer_card_idx, usable_ace_idx)
    """
    player_sum, dealer_card, usable_ace = obs

    return player_sum - 4, dealer_card - 1, int(usable_ace)