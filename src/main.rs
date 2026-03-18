use ndarray::{Array1, Array2, array, s};



fn main() {
    let y_pred: Array2<f64> = array![
        [0.7, 0.1],
        [0.2, 0.9],
        [0.4, 0.3]
    ];

    let y_true: Array2<f64> = array![
        [1.0, 0.0],
        [0.0, 1.0],
        [0.6, 0.4]
    ];

    let a_prev: Array2<f64> = array![
        [1.2, -0.5, 0.8],
        [0.3, 1.1, -0.2],
        [-0.4, 0.7, 1.5]
    ];

    let grad_w = compute(&y_pred, &y_true, &a_prev);

    println!("Градиент по весам выходного слоя:");
    println!("{:.4}", grad_w);
}

fn compute(
    y_pred: &Array2<f64>, y_true: &Array2<f64>, a_prev: &Array2<f64>
) -> Array2<f64> {
    let batch_size = y_pred.nrows() as f64;

    let error= y_pred - y_true;

    let delta = 2.0 * &error;

    let grad_w = a_prev.t().dot(&delta)/batch_size;

    grad_w
} 