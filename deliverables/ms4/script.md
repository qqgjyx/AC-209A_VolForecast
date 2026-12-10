# Milestone 4 video: script and recording checklist

Group 38. Limit 6:00, target about 5:30. Slides: `slides.pdf` (pages 1 to 9; page 10 is the
references and page 11 a backup, neither is presented). Each speaker appears once,
in the order below, on camera while speaking. The text is what the `%% Read:` comments in
`slides.tex` say; change the wording to your own voice, keep the numbers and the length.
About 140 words is one minute.

| Slides | Speaker | Topic | Words | Time |
|---|---|---|---|---|
| 1 | everyone, then Juntang | names, project | 30 | 0:20 |
| 2-3 | Juntang | question; data and EDA | 125 | 0:55 |
| 4 | Simon | models, training, scoring | 85 | 0:40 |
| 5-6 | Shuo | Q1 on the test years; against Milestone 3 | 135 | 1:00 |
| 7-8 | Ashley | stress weeks; feature blocks | 155 | 1:10 |
| 9 | Terry | conclusions, limits, future work, AI statement | 95 | 0:45 |

## Slide 1: everyone

We record separately and Terry merges the clips, so everyone starts their own clip with
"Hi, I'm <name>", with the slides and your face both visible.

**Juntang** (on the title slide): Hi, I'm Juntang. We are group 38, and our project is
forecasting next week's volatility for S&P 500 stocks.

## Slides 2-3: Juntang

**Slide 2.** Volatility decides risk limits, margins and option prices. The standard forecast is
HAR: one small regression per stock on its own past variance. Our question: does one model,
pooled over all stocks and using many features, forecast better in years it was never tuned on?
And which features matter, also in stress weeks?

**Slide 3.** Our data are daily prices for every company that was in the index since 2005, plus
market series and earnings dates. To see what HAR misses, we plot its average error each week
against the change in the VIX, and by whether earnings are due. We see that HAR forecasts too
low after the VIX jumps and before earnings. So we add market and earnings features.

## Slide 4: Simon

We compare per-stock HAR, pooled HAR and GARCH with three pooled models on 183 features: ridge
and lasso, gradient-boosted trees, and trees fit to ridge's residuals. Every model is refit each
January on all earlier data. We tuned everything on 2016 to 2018, froze one configuration, and
only then ran the test years. We score with QLIKE, a loss that stays valid when the target is
noisy; lower is better.

## Slides 5-6: Shuo

**Slide 5.** To answer whether the pooled models beat HAR, we plot each model's QLIKE on the
test years relative to per-stock HAR; bars to the left are better. We see that ridge is 17.6
percent better, the stack of ridge and trees 18.9 percent, and both are significant after
correcting for multiple tests. Pooling HAR alone is not significant, and GARCH is worse. So the
gain comes from the features, not from pooling.

**Slide 6.** How does this compare with Milestone 3? There, on validation, ridge was 15 percent
better than HAR. On eight test years it had never seen, it is 17.6 percent better, and every
pooled model gains more on test than on validation. So the validation result was not overfit.

## Slides 7-8: Ashley

**Slide 7.** To answer whether the gain holds in a crisis, we plot the running gap to HAR over
the test years; a falling line is a gain, and grey bands are stress weeks, when the VIX is above
30. We see a steady fall in calm weeks and steps down in March 2020 and April 2025. In stress
weeks ridge's loss is 0.36 against 0.51 for HAR. So the gain holds under stress. Trees alone
gain less there, and in a 2008 check they failed, so ridge is our primary model.

**Slide 8.** To answer which features matter, we refit ridge and the trees without each feature
block and plot how much the loss rises; a bar to the right means the block helps. We see one
block stand out: earnings timing, worth 5 percent for ridge and 10 for the trees. The other
blocks overlap, so removing one changes little. So the model is HAR plus a market correction
plus knowing when earnings are due.

## Slide 9: Terry

To conclude. One pooled ridge model beats per-stock HAR by 17.6 percent on eight unseen years,
in every year and in stress weeks, and the result is significant. The gain comes from earnings
timing and the market state on top of HAR. What did not work: GARCH, trees alone in a crisis,
and our evolved factors. Limits: we use daily data, and we have only 29 stress weeks. Next:
earnings dates for delisted firms, intraday data, and quarterly refits. We used Claude Code for
code and drafting, as stated in the report. Thank you.

## Recording checklist

- One Zoom meeting, everyone's camera on, one person shares `slides.pdf` full screen and records
  (Record > Record on this computer, "Record active speaker with shared screen").
- Before recording: each person reads their part once aloud with a timer. Total must be under
  6:00; if it is over, cut words, do not speed up.
- During: the speaker's video must be visible next to the slides for their whole part; the
  sharer advances on "next slide".
- If one take fails, record again from slide 1; a single clean take is easier than editing.
  Fallback if schedules do not match: each person records their own part over the same PDF and
  one person joins the clips in order.
- After: check the file length (under 6:00) and that all five faces appear. Upload to YouTube as
  **Unlisted** (not Private), or to Drive with "anyone with the link can view". Open the link in
  a private browser window to confirm it plays without signing in.
- Submit the link as a **comment on the Canvas submission**. It must stay viewable until
  January 31, 2027.
