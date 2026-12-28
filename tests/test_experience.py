from jobmatch.experience import min_years


def test_min_years_phrasings():
    assert min_years("- 3-8+ years experience in Data Analysis") == 3
    assert min_years("4 to 8 years of production engineering experience") == 4
    assert min_years("2+ years of experience in strategy") == 2
    assert min_years("0-1 yrs exp in sales") == 0
    assert min_years("Minimum 5 years' experience; 2 years experience with SQL preferred") == 2
    assert min_years("We were founded 10 years ago and serve 50 countries.") is None
    assert min_years("") is None
