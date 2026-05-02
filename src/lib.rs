mod engine;
mod nn;

#[cfg(test)]
mod tests {
    use crate::{engine::Value, nn::MLP};

    #[test]
    fn test_example_from_video() {
        // https://youtu.be/VMj-3S1tku0?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&t=6894
        let n = MLP::new(3, &[4, 4, 1]);
        let xs: Vec<Vec<Value>> = [
            [2.0, 3.0, -1.0],
            [3.0, -1.0, 0.5],
            [0.5, 1.0, 1.0],
            [1.0, 1.0, -1.0],
        ]
        .map(|row| row.map(Value::new).to_vec())
        .to_vec();
        let ys = [1.0, -1.0, -1.0, 1.0];

        assert_eq!(n.parameters().len(), 41);

        let total_steps = 50000;
        let mut learning_rate = 0.1;
        let decay_rate = (0.001_f64 / 0.1).powf(1.0 / total_steps as f64);

        // Learn via gradient descent
        for step in 0..total_steps {
            let ypred: Vec<Vec<Value>> = xs.iter().map(|x| n.forward(x)).collect();
            // Calculate loss; forward propogation
            let loss = ypred
                .iter()
                .zip(ys.iter())
                .map(|(pred, &y)| {
                    let diff = &pred[0] - &Value::new(y);
                    diff.pow(2.0)
                })
                .reduce(|acc, l| &acc + &l)
                .unwrap();

            if step % 100 == 0 {
                println!(
                    "step {step:10} | lr = {learning_rate:.10} | loss = {:.10}",
                    loss.0.borrow().data
                );
            }
            // Reset any accumulated grad from previous step
            n.reset_grad();
            // Run back propogation
            loss.backward();
            n.step(learning_rate);

            // decay the learning rate, with a floor so it never hits zero
            learning_rate = (learning_rate * decay_rate).max(0.00001);
        }

        let ypred: Vec<Vec<Value>> = xs.iter().map(|x| n.forward(x)).collect();
        for (pred, &y) in ypred.iter().zip(ys.iter()) {
            assert!((pred[0].0.borrow().data - y).abs() < 0.01);
            println!("pred: {:.4} expected: {:.4}", pred[0].0.borrow().data, y);
        }
    }
}
