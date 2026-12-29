import { Link } from "react-router-dom";
import { usePublicConfig } from "../../lib/publicMode";
import { LegalPage, ToFill } from "./LegalPage";

export function Terms() {
  const { termsVersion, keepHours, maxHours } = usePublicConfig();
  return (
    <LegalPage title="Terms of use">
      <p>
        Version: {termsVersion || "draft"}. Operated by <ToFill>legal name and address of the operator</ToFill>.
      </p>
      <section>
        <h2>1. What Wilsify does</h2>
        <p>Wilsify listens to a song you upload or play into the microphone and suggests its chords, key, tempo and sheet music for practice. The results are made by software and can be wrong.</p>
      </section>
      <section>
        <h2>2. Your account</h2>
        <p>You need an account to upload songs. Keep your password private and tell us if someone else uses your account. Minimum age: <ToFill>lawyer to decide, and what is needed for users under 18</ToFill>.</p>
      </section>
      <section>
        <h2>3. Files you upload</h2>
        <ul>
          <li>Upload only songs and sheet music you own or have the right to use in this way. You confirm this before each upload.</li>
          <li>We record that confirmation: your user ID, the time, a fingerprint of the file and the version of these terms. We do not record the file's name or its sound.</li>
          <li>You keep all your rights in what you upload. You allow us to copy and process the file only to give you the results.</li>
          <li>Your uploads are not used to train AI models.</li>
        </ul>
      </section>
      <section>
        <h2>4. How long we keep files</h2>
        <p>
          Uploaded files, and everything made from them on our server, can be opened only by you. They are deleted {keepHours} hours after you last use them, and at most {maxHours} hours after the upload. If a job is still working on a
          file at that moment, it is deleted as soon as the job ends. You can also press "Delete now". The results you save to your Library (chords, key, tempo) stay in your account until you delete them.
        </p>
      </section>
      <section>
        <h2>5. What you must not do</h2>
        <ul>
          <li>Upload songs you have no right to use, or share results in a way that breaks someone's copyright.</li>
          <li>Try to open other people's files, get around limits, or overload the service.</li>
          <li>Use the service for anything against the law.</li>
        </ul>
      </section>
      <section>
        <h2>6. Copyright complaints</h2>
        <p>
          If you think something here uses your work without permission, follow the steps on the <Link to="/copyright" className="underline">Copyright complaints</Link> page. We may remove files, and close accounts that break copyright again and
          again. <ToFill>lawyer to define the repeat rule</ToFill>
        </p>
      </section>
      <section>
        <h2>7. No guarantee, and our responsibility</h2>
        <p>
          We try to keep Wilsify working but can't promise that it is always available or right. Keep your own copy of your files. <ToFill>lawyer to add the limit of liability that Indian law allows</ToFill>
        </p>
      </section>
      <section>
        <h2>8. Payment</h2>
        <p><ToFill>prices, renewals, cancelling and refunds, before any paid plan starts</ToFill></p>
      </section>
      <section>
        <h2>9. Changes, ending and law</h2>
        <p>
          We will tell you about important changes to these terms and ask for your confirmation again. You can stop using Wilsify and delete your account at any time. These terms follow the law of India, courts of <ToFill>city, lawyer to confirm</ToFill>.
        </p>
      </section>
      <section>
        <h2>10. Contact</h2>
        <p><ToFill>support email and grievance officer's name</ToFill></p>
      </section>
    </LegalPage>
  );
}
