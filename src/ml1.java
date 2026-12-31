public class ml1 {

    public static void main(String []args){

        DataWindow dataOne= new DataWindow(0.0,1.0,2.0,3.0);
        DataWindow dataTwo= new DataWindow(3.0,2.0,1.0,0.0);
        System.out.println(dataOne.getRmseOfData(dataTwo));

    }
}
