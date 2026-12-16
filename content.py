"""
Editable research content: starter theses, sector scores, macro scenarios.

IMPORTANT: these are DRAFT starting points written to show the structure the
assignment asks for. The team must verify every statement against current
filings / news and rewrite in its own words before submission.
"""
import pandas as pd

THESIS_QUESTIONS = [
    "Why include it in the portfolio?",
    "What might the market be misunderstanding?",
    "Primary growth catalysts",
    "Major downside risks",
    "What would invalidate the thesis?",
]

THESES = {
    "MSFT": ["Diversified, largely recurring revenue across cloud, productivity software and enterprise; very strong balance sheet acts as a quality anchor.",
             "Durability of enterprise AI monetisation through its existing customer distribution may be under-appreciated.",
             "Azure growth, AI assistant adoption in Office/enterprise, operating leverage.",
             "AI data-centre capex may not earn adequate returns; antitrust/regulatory scrutiny; cloud price competition.",
             "Sustained Azure deceleration versus peers, or free-cash-flow margin falling as capex rises without matching revenue."],
    "NVDA": ["Leader in accelerated computing with a software ecosystem (CUDA) that creates switching costs.",
             "Often priced as a cyclical chip maker while part of its moat is platform/software lock-in.",
             "Data-centre build-out, new product generations, growth in AI inference demand.",
             "High customer concentration among hyperscalers, export controls, custom-silicon competition, demand cyclicality, rich valuation.",
             "Hyperscaler capex cuts or gross-margin compression from competition."],
    "AVGO": ["Combines semiconductors (custom AI accelerators, networking) with infrastructure software cash flows.",
             "Software cash flows may make earnings less cyclical than a pure semiconductor name.",
             "Custom accelerator ramps with large cloud customers; cross-selling acquired software.",
             "Acquisition-related leverage, customer concentration, software customer churn.",
             "Loss of a key custom-chip customer or sharp software revenue decline."],
    "GOOGL": ["Dominant search and video platforms plus a growing cloud business, with a strong net cash position.",
             "Fears of AI disrupting search may be overstated given its distribution, in-house models and chips.",
             "Cloud margin expansion, AI monetisation in search and cloud, share buybacks.",
             "Antitrust remedies, loss of search share to AI assistants, higher capex.",
             "Measurable, sustained decline in search query share or ad pricing."],
    "META": ["Global advertising platform with very large engagement and strong cash generation.",
             "AI-driven ad targeting may be lifting advertiser returns more than the market credits.",
             "AI-improved ad pricing, messaging monetisation, cost discipline.",
             "Heavy capex (AI and Reality Labs), regulation and privacy rules, advertising cyclicality.",
             "Capex growth without revenue acceleration, or regulatory limits on targeting."],
    "JPM": ["Largest, most diversified US bank; scale and capital strength provide resilience through the cycle.",
             "Earnings power across the rate cycle may be more stable than bank multiples imply.",
             "Net interest income, investment-banking recovery, capital returns.",
             "Credit losses in a recession, falling rates compressing margins, capital regulation.",
             "Rising charge-offs well above plan or materially tighter capital rules."],
    "V": ["Asset-light global payments network with high margins and pricing power.",
             "Runway from cash-to-card shift and value-added services may be under-appreciated.",
             "Cross-border travel volumes, value-added services, emerging-market digitisation.",
             "Interchange regulation, litigation, competition from alternative payment rails.",
             "Legislated fee caps or sustained loss of payment volume share."],
    "LLY": ["Leading position in GLP-1 diabetes/obesity therapies plus a deep pipeline.",
             "The addressable market and its manufacturing scale advantage may still be underestimated.",
             "Manufacturing capacity expansion, new formulations and indications.",
             "Drug-pricing policy, competition, very high valuation multiple.",
             "A safety signal, or price cuts well beyond expectations."],
    "JNJ": ["Defensive, diversified health care (pharma + medtech) with a strong balance sheet and dividend.",
             "Pipeline launches may offset patent expiries better than feared.",
             "Oncology/immunology launches, medtech growth.",
             "Litigation, patent cliffs, drug-pricing policy.",
             "Key pipeline failures or adverse litigation outcomes."],
    "COST": ["Membership model creates recurring fee income and loyal customers; defensive consumer exposure.",
             "Consistent compounding may justify a persistent premium multiple.",
             "Membership fee increases, new warehouses, international expansion.",
             "Premium valuation, consumer slowdown, margin pressure.",
             "Falling membership renewal rates."],
    "PG": ["Defensive consumer staples with strong brands, pricing power and a long dividend record.",
             "Productivity programmes may sustain margins through input-cost swings.",
             "Premiumisation, cost savings, emerging-market growth.",
             "Input costs, currency, private-label competition.",
             "Persistent volume declines with margin compression."],
    "CAT": ["Exposure to infrastructure, mining and power generation demand; growing services revenue.",
             "Services and power-generation demand may make earnings less cyclical than history suggests.",
             "Infrastructure spending, data-centre power generation, mining capex.",
             "Cyclical downturn, China, commodity prices.",
             "Sustained backlog decline."],
    "XOM": ["Integrated energy with low-cost production; diversifies the portfolio against inflation and geopolitical oil shocks.",
             "Its hedging value inside a growth-heavy portfolio may be overlooked.",
             "Production growth from low-cost assets, cost cuts, capital returns.",
             "Oil-price declines, energy-transition policy.",
             "Sustained low oil prices or a lapse in capital discipline."],
    "NEE": ["Regulated utility plus a large renewables developer; benefits from rising electricity demand.",
             "Power-demand growth (including data centres) may be under-appreciated.",
             "Renewables backlog, load growth, rate-base growth.",
             "Interest-rate sensitivity, renewable tax-credit policy, storm costs.",
             "Policy changes that erode renewables economics, or a sharp rise in long-term rates."],
}

CONVICTION = {"MSFT": 5, "NVDA": 4, "AVGO": 3, "GOOGL": 5, "META": 3, "JPM": 4,
              "V": 4, "LLY": 4, "JNJ": 3, "COST": 3, "PG": 3, "CAT": 3, "XOM": 3, "NEE": 3}

SECTOR_CRITERIA = ["Industry growth", "Competitive dynamics", "Profitability",
                   "Valuation (5 = cheap)", "Economic resilience",
                   "Regulatory risk (5 = low)", "Tech disruption (5 = beneficiary)",
                   "Growth catalysts"]

SECTOR_SCORES = pd.DataFrame({
    "Information Technology": [5, 4, 5, 2, 3, 3, 5, 5],
    "Communication Services": [4, 4, 4, 3, 3, 2, 4, 4],
    "Financials":             [3, 3, 4, 4, 2, 3, 3, 3],
    "Health Care":            [3, 3, 4, 4, 5, 2, 4, 4],
    "Consumer Discretionary": [3, 3, 3, 2, 2, 4, 3, 3],
    "Consumer Staples":       [2, 3, 3, 3, 5, 4, 3, 2],
    "Energy":                 [2, 3, 3, 4, 2, 3, 2, 3],
    "Industrials":            [3, 3, 3, 3, 3, 4, 3, 4],
    "Utilities":              [3, 4, 3, 3, 5, 2, 3, 4],
    "Materials":              [2, 3, 3, 3, 2, 3, 2, 2],
    "Real Estate":            [2, 3, 3, 3, 3, 4, 2, 2],
}, index=SECTOR_CRITERIA).T

# Approximate S&P 500 sector weights (%). VERIFY against the latest S&P factsheet.
BENCH_SECTOR_WEIGHTS = {
    "Information Technology": 34.0, "Financials": 13.0, "Communication Services": 10.0,
    "Consumer Discretionary": 10.0, "Health Care": 9.0, "Industrials": 8.0,
    "Consumer Staples": 5.0, "Energy": 3.0, "Utilities": 2.5, "Real Estate": 2.0,
    "Materials": 2.0,
}

MACRO_SCENARIOS = pd.DataFrame({
    "Scenario": ["Bullish", "Base case", "Bearish"],
    "Narrative": [
        "Soft landing: inflation drifts toward target, Fed eases gradually, earnings broaden beyond mega-caps.",
        "Slow growth, sticky but contained inflation, limited rate cuts, earnings growth led by quality/AI beneficiaries.",
        "Recession: unemployment rises, credit spreads widen, earnings fall and valuation multiples compress.",
    ],
    "Probability %": [25, 50, 25],
    "S&P 500 12m return %": [15.0, 6.0, -25.0],
    "Positioning response": [
        "Keep growth / AI exposure at caps; trim defensives toward benchmark.",
        "Hold research-driven weights; rebalance quarterly.",
        "Rotate toward min-variance weights; raise staples/health care/utilities within caps.",
    ],
})

MONITORING = pd.DataFrame({
    "What we monitor": ["Position weights", "Sector weights", "Portfolio drawdown",
                        "Tracking error vs S&P 500 TR", "Valuation upside",
                        "Thesis invalidation triggers", "Macro regime",
                        "Liquidity"],
    "Frequency": ["Daily", "Daily", "Daily", "Monthly", "Quarterly (post-earnings)",
                  "Quarterly", "Monthly", "Monthly"],
    "Trigger / action": [
        "> 15% -> trim back to target at next rebalance (hard limit).",
        "> 30% -> trim immediately (hard limit).",
        "-10% from peak: committee review; -15%: shift toward min-variance weights.",
        "> 8% annualised: review active bets.",
        "Stock > 15% above fair value: trim; > 25% below: review for add.",
        "Any trigger listed in the thesis -> exit or downsize within 10 trading days.",
        "Yield curve, HY spreads, unemployment trend vs scenario table.",
        "Position > 1% of average daily volume: stage trades.",
    ],
})

CHALLENGE_QUESTIONS = [
    "Why should we invest in your portfolio instead of simply purchasing an S&P 500 ETF?",
    "Which company in your portfolio represents the greatest investment risk?",
    "Which stock would you remove first if market conditions deteriorated?",
    "Is your portfolio genuinely diversified, or does it contain hidden common risk exposures?",
    "What happens if your three largest holdings decline simultaneously?",
    "Why should we trust your expected return assumptions?",
    "How sensitive are your valuations to interest rates and growth expectations?",
    "What happens if historical correlations no longer hold?",
    "Under what circumstances would your minimum variance portfolio perform poorly?",
    "If your portfolio underperforms the benchmark for two consecutive years, would you change your investment strategy?",
    "What is the strongest argument against your own investment thesis?",
    "If you were investing your own USD 10 million, would you construct exactly the same portfolio? Why?",
]
