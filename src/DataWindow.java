public class DataWindow {

    private final int dataLen;
    private final double[] data;

    public DataWindow(int length) {
        if (length < 0) {
            throw new IllegalArgumentException("Window length must be non-negative.");
        }
        this.dataLen = length;
        this.data = new double[length];

    }
    public void set(int index, double value) {
        data[index] = value; // throws if index is out of bounds
    }
    public void add(double value) {
        if (data.length == 0) {
            throw new IllegalStateException("Window has no capacity.");
        }
        System.arraycopy(data, 1, data, 0, data.length - 1);
        data[data.length - 1] = value;
    }

    public double[] getData() {
        return data.clone();
    }

    public double getRmseOfData(DataWindow other) {
        if (other == null) {
            throw new IllegalArgumentException("Other DataWindow must not be null.");
        }
        if (this.data.length != other.data.length) {
            throw new IllegalArgumentException("DataWindow lengths must match.");
        }

        double sumSquaredError = 0.0;
        for (int i = 0; i < data.length; i++) {
            double diff = this.data[i] - other.data[i];
            sumSquaredError += diff * diff;
        }

        double mse = sumSquaredError / data.length;
        return Math.sqrt(mse);

    }
    public double getSlope(DataWindow other){
        if(other==null){
            throw new IllegalArgumentException("other DataWindow must not be null");
        }
        if(this.data.length!=other.data.length){
            throw new IllegalArgumentException("DataWindows must have same length");
        }
        double avgX= 0;
        double avgY=0;
        for(int i=0;i<data.length;i++){
            avgX+=this.data[i];
            avgY+=other.data[i];
        }
        avgX/=this.data.length;
        avgY/=other.data.length;

        double sumNumeratorSlope=0.0;
        double sumDenominatorSlope=0.0;
        for (int i=0; i<data.length;i++){
            double dx= this.data[i]-avgX;
            double dy= other.data[i]-avgY;
             sumNumeratorSlope+= dx*dy;
             sumDenominatorSlope+= dx*dx;
        }
        if(sumDenominatorSlope==0){
            throw new IllegalArgumentException("all X values must not be identical");
        }
        return sumNumeratorSlope/sumDenominatorSlope;

    }
    public double getIntercept(DataWindow other){
        if (other==null){
            throw new IllegalArgumentException("Other DataWindow must not be null.");
        }
        if(this.data.length!=other.data.length){
            throw new IllegalArgumentException("DataWindow lengths must match");
        }
        double avgIntercept= 0.0;
        double slope= this.getSlope(other);
        for(int i=0; i<data.length;i++){
            avgIntercept+= other.data[i]-slope*this.data[i];
        }
        return avgIntercept/this.data.length;

    }
    public double[] predictOutput(DataWindow other, double[] input){
        if (input == null) {
            throw new IllegalArgumentException("Input array must not be null.");
        }
        if (input.length != this.data.length) {
            throw new IllegalArgumentException("Input length must match DataWindow length.");
        }

        double slope= this.getSlope(other);
        double intercept= this.getIntercept(other);
        double[] output= new double[input.length];

        for(int i=0; i<data.length;i++){
            output[i]=slope*input[i]+intercept;
        }
        return output;
    }
    public double[] predictInput(DataWindow other, double[] output){
        if(other==null){
            throw new IllegalArgumentException("Other DataWindow must not be null");
        }
        if(output==null){
            throw new IllegalArgumentException("Output array must not be null");
        }
        if(output.length!=this.data.length){
            throw new IllegalArgumentException("Output length must mathc DataWindow length");
        }
        double slope= this.getSlope(other);
        if (slope == 0.0) {
            throw new IllegalArgumentException("Cannot predict input when slope is zero.");
        }
        double intercept= this.getIntercept(other);
        double[] input= new double[this.data.length];
        for(int i=0; i<this.data.length;i++){
            input[i]= (output[i]-intercept)/slope;
        }
        return input;
    }
}
