import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.DoublePredicate;
import java.util.function.DoubleSupplier;

/**
 * Dependency-free test suite for DataWindow (Java 16+).
 * PASS = correct, FAIL = broken behaviour, WARN = edge-case weakness (does not fail the run).
 * Error % = |actual - expected| / |expected| * 100, shown as n/a when expected is 0.
 */
public class ml1 {

    private static final double TOL = 1e-9;

    private enum Status { PASS, FAIL, WARN }

    private record CheckResult(String section, String name, Status status, String detail, double errorPct) {}

    private static final List<CheckResult> results = new ArrayList<>();
    private static String section = "";

    public static void main(String[] args) {
        System.out.println("=== ml1 DataWindow Test Suite ===");

        run("1. Constructor", ml1::testConstructor);
        run("2. set / getData", ml1::testSetAndGet);
        run("3. RMSE", ml1::testRmse);
        run("4. Slope and intercept", ml1::testRegression);
        run("5. Noisy data accuracy", ml1::testNoisyData);
        run("6. Prediction", ml1::testPrediction);
        run("7. Validation guards", ml1::testGuards);
        run("8. Randomized (seeded)", ml1::testRandomized);
        run("9. Large window", ml1::testLargeWindow);
        run("10. Robustness probes", ml1::testRobustness);

        boolean ok = printSummary();
        if (!ok) System.exit(1);
    }

    // ---------------------------------------------------------------- tests

    private static void testConstructor() {
        throwsIae("length 0", () -> new DataWindow(0));
        throwsIae("length -1", () -> new DataWindow(-1));
        throwsIae("length Integer.MIN_VALUE", () -> new DataWindow(Integer.MIN_VALUE));
        isTrue("length 1 allowed", new DataWindow(1).getData().length == 1, "length=1");
        arrayNear("new window is all zeros", new double[5], new DataWindow(5).getData());
    }

    private static void testSetAndGet() {
        DataWindow w = window(1, 2, 3);
        w.set(1, 42);
        arrayNear("set overwrites one slot", new double[]{1, 42, 3}, w.getData());

        throwsIae("set NaN", () -> w.set(0, Double.NaN));
        throwsIae("set +Infinity", () -> w.set(0, Double.POSITIVE_INFINITY));
        throwsIae("set -Infinity", () -> w.set(0, Double.NEGATIVE_INFINITY));
        throwsEx("set index -1", IndexOutOfBoundsException.class, () -> w.set(-1, 1));
        throwsEx("set index == length", IndexOutOfBoundsException.class, () -> w.set(3, 1));
        arrayNear("rejected set leaves data unchanged", new double[]{1, 42, 3}, w.getData());

        double[] copy = w.getData();
        copy[0] = 999;
        near("getData returns a defensive copy", 1, w.getData()[0]);

        DataWindow extreme = window(Double.MAX_VALUE, -Double.MAX_VALUE, Double.MIN_VALUE);
        isTrue("extreme finite values stored",
                Arrays.equals(extreme.getData(), new double[]{Double.MAX_VALUE, -Double.MAX_VALUE, Double.MIN_VALUE}),
                Arrays.toString(extreme.getData()));
    }

    private static void testRmse() {
        DataWindow a = window(1, 2, 3);
        DataWindow b = window(2, 4, 6);
        near("identical windows", 0, a.getRmseOfData(window(1, 2, 3)));
        near("known value sqrt(14/3)", Math.sqrt(14.0 / 3), a.getRmseOfData(b));
        near("symmetric", a.getRmseOfData(b), b.getRmseOfData(a));
        near("constant offset of 3", 3, a.getRmseOfData(window(4, 5, 6)));
        near("negative values", 2, window(-1, -1).getRmseOfData(window(1, 1)));
        near("length 1 is |a - b|", 7.5, window(-2.5).getRmseOfData(window(5)));
    }

    private static void testRegression() {
        line("y = 2x + 1", new double[]{1, 2, 3, 4}, 2, 1);
        line("y = -3x + 7", new double[]{1, 2, 3, 4, 5}, -3, 7);
        line("y = 0.25x - 4.5", new double[]{-10, -5, 0, 5, 10}, 0.25, -4.5);
        line("unordered x", new double[]{9, -2, 4, 0}, 1.5, 2);
        line("two points", new double[]{3, 8}, 4, -2);
        line("x with offset 1e6", new double[]{1_000_001, 1_000_002, 1_000_003}, 2, 5);

        DataWindow x = window(1, 2, 3);
        DataWindow flat = window(5, 5, 5);
        near("constant y: slope", 0, x.getSlope(flat));
        near("constant y: intercept", 5, x.getIntercept(flat));

        DataWindow vx = window(-1, 0, 1);
        DataWindow vy = window(1, 0, 1);
        near("V-shaped y: slope", 0, vx.getSlope(vy));
        near("V-shaped y: intercept", 2.0 / 3, vx.getIntercept(vy));

        throwsIae("identical x", () -> window(7, 7, 7).getSlope(window(0, 2, 4)));
        throwsIae("identical x and y", () -> window(7, 7).getSlope(window(3, 3)));
        throwsIae("0.0 and -0.0 count as identical", () -> window(0.0, -0.0).getSlope(window(1, 2)));
        throwsIae("single point", () -> window(1).getSlope(window(2)));
        throwsIae("intercept with identical x", () -> window(7, 7).getIntercept(window(1, 2)));
    }

    private static void testNoisyData() {
        // Worked by hand: slope 0.6, intercept 2.2, SSE 2.4, SST 6
        double[] xs = {1, 2, 3, 4, 5};
        double[] ys = {2, 4, 5, 4, 5};
        DataWindow x = window(xs);
        DataWindow y = window(ys);
        double[] pred = x.predictOutput(y, xs);

        System.out.println("      x   actual  predicted  residual  error %");
        double sse = 0, sst = 0, sumRes = 0, sumPct = 0;
        double meanY = Arrays.stream(ys).average().orElseThrow();
        for (int i = 0; i < xs.length; i++) {
            double res = ys[i] - pred[i];
            double pct = Math.abs(res / ys[i]) * 100;
            System.out.printf("  %5.1f  %7.3f  %9.3f  %8.3f  %6.2f%%%n", xs[i], ys[i], pred[i], res, pct);
            sse += res * res;
            sst += (ys[i] - meanY) * (ys[i] - meanY);
            sumRes += res;
            sumPct += pct;
        }
        double rmse = y.getRmseOfData(window(pred));
        double r2 = 1 - sse / sst;
        double mape = sumPct / xs.length;
        System.out.printf("  Model fit: RMSE=%.6f  R^2=%.4f  MAPE=%.2f%%%n", rmse, r2, mape);

        near("slope", 0.6, x.getSlope(y));
        near("intercept", 2.2, x.getIntercept(y));
        arrayNear("predictions", new double[]{2.8, 3.4, 4.0, 4.6, 5.2}, pred);
        near("RMSE", Math.sqrt(0.48), rmse);
        near("R^2", 0.6, r2);
        near("MAPE %", 18.8, mape);
        near("residuals sum to zero", 0, sumRes);
    }

    private static void testPrediction() {
        DataWindow x = window(1, 2, 3, 4);
        DataWindow y = window(3, 5, 7, 9);
        double[] in = {-10, 0, 2.5, 100};
        double[] out = {-19, 1, 6, 201};

        arrayNear("predictOutput with extrapolation", out, x.predictOutput(y, in));
        arrayNear("predictInput inverse", in, x.predictInput(y, out));
        arrayNear("round trip x -> y -> x", in, x.predictInput(y, x.predictOutput(y, in)));
        arrayNear("input array not modified", new double[]{-10, 0, 2.5, 100}, in);
        arrayNear("windows not modified (x)", new double[]{1, 2, 3, 4}, x.getData());
        arrayNear("windows not modified (y)", new double[]{3, 5, 7, 9}, y.getData());
        arrayNear("constant y predicts the constant", new double[]{5, 5},
                window(1, 2, 3).predictOutput(window(5, 5, 5), new double[]{10, 20}));
    }

    private static void testGuards() {
        DataWindow x = window(1, 2);
        DataWindow y = window(3, 5);
        DataWindow shorter = window(1);
        double[] one = {1};

        throwsIae("rmse null", () -> x.getRmseOfData(null));
        throwsIae("rmse length mismatch", () -> x.getRmseOfData(shorter));
        throwsIae("slope null", () -> x.getSlope(null));
        throwsIae("slope length mismatch", () -> x.getSlope(shorter));
        throwsIae("intercept null", () -> x.getIntercept(null));
        throwsIae("intercept length mismatch", () -> x.getIntercept(shorter));
        throwsIae("predictOutput null other", () -> x.predictOutput(null, one));
        throwsIae("predictOutput null input", () -> x.predictOutput(y, null));
        throwsIae("predictOutput empty input", () -> x.predictOutput(y, new double[0]));
        throwsIae("predictOutput length mismatch", () -> x.predictOutput(shorter, one));
        throwsIae("predictInput null other", () -> x.predictInput(null, one));
        throwsIae("predictInput null output", () -> x.predictInput(y, null));
        throwsIae("predictInput empty output", () -> x.predictInput(y, new double[0]));
        throwsIae("predictInput length mismatch", () -> x.predictInput(shorter, one));
        throwsIae("predictInput zero slope", () -> x.predictInput(window(5, 5), one));
        throwsIae("predictInput identical x", () -> window(2, 2).predictInput(y, one));
    }

    private static void testRandomized() {
        Random rnd = new Random(42);
        int trials = 1000;
        double maxSlopeErr = 0, maxInterceptErr = 0, maxRefErr = 0;
        int worseLines = 0;

        for (int t = 0; t < trials; t++) {
            int n = 5 + rnd.nextInt(46);
            double m = (rnd.nextBoolean() ? 1 : -1) * (0.5 + rnd.nextDouble() * 99.5);
            double b = rnd.nextDouble() * 200 - 100;
            double[] xs = new double[n], exact = new double[n], noisy = new double[n];
            double sx = 0, sy = 0, sxy = 0, sxx = 0;
            for (int i = 0; i < n; i++) {
                xs[i] = rnd.nextDouble() * 200 - 100;
                exact[i] = m * xs[i] + b;
                noisy[i] = exact[i] + rnd.nextGaussian() * 5;
                sx += xs[i];
                sy += noisy[i];
                sxy += xs[i] * noisy[i];
                sxx += xs[i] * xs[i];
            }
            DataWindow x = window(xs);
            maxSlopeErr = Math.max(maxSlopeErr, Math.abs((x.getSlope(window(exact)) - m) / m) * 100);
            maxInterceptErr = Math.max(maxInterceptErr, Math.abs(x.getIntercept(window(exact)) - b));

            // Cross-check noisy fits against the normal-equation formula
            DataWindow y = window(noisy);
            double refSlope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
            double slope = x.getSlope(y);
            maxRefErr = Math.max(maxRefErr, Math.abs(slope - refSlope));

            // Least squares: nudging the fitted line must never lower the RMSE
            double icpt = x.getIntercept(y);
            double best = y.getRmseOfData(window(x.predictOutput(y, xs)));
            double[] nudged = new double[n];
            for (int i = 0; i < n; i++) nudged[i] = (slope + 0.01) * xs[i] + icpt;
            if (y.getRmseOfData(window(nudged)) < best) worseLines++;
        }
        isTrue("slope recovery, max error " + sci(maxSlopeErr) + "%", maxSlopeErr < 1e-7, trials + " trials");
        isTrue("intercept recovery, max abs error " + sci(maxInterceptErr), maxInterceptErr < 1e-7, trials + " trials");
        isTrue("matches normal equations, max diff " + sci(maxRefErr), maxRefErr < 1e-6, trials + " trials");
        isTrue("fitted line minimises RMSE", worseLines == 0, worseLines + " violations");
    }

    private static void testLargeWindow() {
        int n = 100_000;
        double[] xs = new double[n], ys = new double[n];
        for (int i = 0; i < n; i++) {
            xs[i] = i;
            ys[i] = 0.5 * i - 3;
        }
        DataWindow x = window(xs);
        DataWindow y = window(ys);
        near("slope (n=100000)", 0.5, x.getSlope(y));
        near("intercept (n=100000)", -3, x.getIntercept(y));
        near("RMSE (n=100000)", 0, y.getRmseOfData(window(x.predictOutput(y, xs))));
    }

    private static void testRobustness() {
        DataWindow x = window(1, 2, 3);
        DataWindow y = window(2, 4, 6);

        probe("predictOutput with NaN input", true,
                () -> x.predictOutput(y, new double[]{Double.NaN})[0], v -> false);
        probe("predictInput with Infinity", true,
                () -> x.predictInput(y, new double[]{Double.POSITIVE_INFINITY})[0], v -> false);
        probe("RMSE of values near 1e200 (true: 2e200)", false,
                () -> window(1e200).getRmseOfData(window(-1e200)), v -> close(2e200, v));
        probe("slope with x near 1e308 (true: 2e-298)", false,
                () -> window(1e308, 1.5e308).getSlope(window(0, 1e10)),
                v -> Math.abs(v - 2e-298) < 1e-306);
        probe("slope with x spread 1e-200 (true: 1)", false,
                () -> window(0, 1e-200).getSlope(window(0, 1e-200)), v -> close(1, v));
        probe("predictInput when true slope is 0 but rounds to ~1e-17", true,
                () -> window(0.1, 0.2, 0.3, 0.4)
                        .predictInput(window(0.1, 0.3, 0.3, 0.1), new double[]{1})[0],
                v -> false);
    }

    // ---------------------------------------------------------------- helpers

    private static DataWindow window(double... values) {
        DataWindow w = new DataWindow(values.length);
        for (int i = 0; i < values.length; i++) w.set(i, values[i]);
        return w;
    }

    private static void line(String name, double[] xs, double m, double b) {
        double[] ys = Arrays.stream(xs).map(v -> m * v + b).toArray();
        DataWindow x = window(xs);
        DataWindow y = window(ys);
        near(name + ": slope", m, x.getSlope(y));
        near(name + ": intercept", b, x.getIntercept(y));
    }

    private static void run(String title, Runnable body) {
        section = title;
        System.out.println("\n--- " + title + " ---");
        try {
            body.run();
        } catch (Throwable t) {
            record("unexpected exception (rest of section skipped)", Status.FAIL, t.toString(), Double.NaN);
        }
    }

    private static void record(String name, Status status, String detail, double errorPct) {
        results.add(new CheckResult(section, name, status, detail, errorPct));
        System.out.printf("  [%s] %-48s %s%n", status, name, detail);
    }

    private static boolean close(double expected, double actual) {
        return Math.abs(expected - actual) <= TOL * Math.max(1, Math.abs(expected));
    }

    private static double errorPct(double expected, double actual) {
        return expected == 0 ? Double.NaN : Math.abs((actual - expected) / expected) * 100;
    }

    private static String sci(double v) {
        return String.format("%.2e", v);
    }

    private static void near(String name, double expected, double actual) {
        double pct = errorPct(expected, actual);
        String detail = String.format("exp=%.6g got=%.6g abs=%s err=%s",
                expected, actual, sci(Math.abs(actual - expected)),
                Double.isNaN(pct) ? "n/a" : sci(pct) + "%");
        record(name, close(expected, actual) ? Status.PASS : Status.FAIL, detail, pct);
    }

    private static void arrayNear(String name, double[] expected, double[] actual) {
        boolean ok = expected.length == actual.length;
        double maxAbs = 0, maxPct = Double.NaN;
        for (int i = 0; ok && i < expected.length; i++) {
            ok = close(expected[i], actual[i]);
            maxAbs = Math.max(maxAbs, Math.abs(expected[i] - actual[i]));
            double pct = errorPct(expected[i], actual[i]);
            if (!Double.isNaN(pct)) maxPct = Double.isNaN(maxPct) ? pct : Math.max(maxPct, pct);
        }
        String detail = ok
                ? "max abs=" + sci(maxAbs) + " max err=" + (Double.isNaN(maxPct) ? "n/a" : sci(maxPct) + "%")
                : "exp=" + Arrays.toString(expected) + " got=" + Arrays.toString(actual);
        record(name, ok ? Status.PASS : Status.FAIL, detail, maxPct);
    }

    private static void isTrue(String name, boolean condition, String detail) {
        record(name, condition ? Status.PASS : Status.FAIL, detail, Double.NaN);
    }

    private static void throwsIae(String name, Runnable action) {
        throwsEx(name, IllegalArgumentException.class, action);
    }

    private static void throwsEx(String name, Class<? extends Throwable> expected, Runnable action) {
        try {
            action.run();
            record(name, Status.FAIL, "expected " + expected.getSimpleName() + ", nothing thrown", Double.NaN);
        } catch (Throwable t) {
            record(name, expected.isInstance(t) ? Status.PASS : Status.FAIL,
                    t.getClass().getSimpleName() + ": " + t.getMessage(), Double.NaN);
        }
    }

    private static void probe(String name, boolean rejectionIsCorrect, DoubleSupplier action, DoublePredicate good) {
        try {
            double v = action.getAsDouble();
            record(name, good.test(v) ? Status.PASS : Status.WARN, "returned " + v, Double.NaN);
        } catch (IllegalArgumentException e) {
            record(name, rejectionIsCorrect ? Status.PASS : Status.WARN, "threw: " + e.getMessage(), Double.NaN);
        }
    }

    // ---------------------------------------------------------------- report

    private static long count(String sec, Status status) {
        return results.stream()
                .filter(r -> (sec == null || r.section().equals(sec)) && r.status() == status)
                .count();
    }

    private static boolean printSummary() {
        System.out.println("\n=== SUMMARY ===");
        System.out.printf("%-28s %5s %5s %5s%n", "Section", "PASS", "FAIL", "WARN");
        results.stream().map(CheckResult::section).distinct().forEach(s ->
                System.out.printf("%-28s %5d %5d %5d%n",
                        s, count(s, Status.PASS), count(s, Status.FAIL), count(s, Status.WARN)));

        int total = results.size();
        long passed = count(null, Status.PASS);
        long failed = count(null, Status.FAIL);
        long warned = count(null, Status.WARN);
        double worst = results.stream().mapToDouble(CheckResult::errorPct)
                .filter(d -> !Double.isNaN(d)).max().orElse(0);

        System.out.printf("%nTotal checks : %d%n", total);
        System.out.printf("Passed       : %d (%.1f%%)%n", passed, 100.0 * passed / total);
        System.out.printf("Failed       : %d (%.1f%%)%n", failed, 100.0 * failed / total);
        System.out.printf("Warnings     : %d (%.1f%%)%n", warned, 100.0 * warned / total);
        System.out.printf("Worst numeric error in value checks: %s%%%n", sci(worst));

        for (Status s : new Status[]{Status.FAIL, Status.WARN}) {
            if (count(null, s) == 0) continue;
            System.out.println("\n" + s + " details:");
            results.stream().filter(r -> r.status() == s)
                    .forEach(r -> System.out.println("  " + r.section() + " | " + r.name() + " | " + r.detail()));
        }

        System.out.println("\n>>> ml1 " + (failed == 0 ? "PASSED" : "FAILED")
                + (warned > 0 ? " (with " + warned + " warnings)" : "") + " <<<");
        return failed == 0;
    }
}