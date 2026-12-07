# DPG-MoE相关消融结果补充

## Ablation results of gating inputs (EER %)

<table>
<thead>
<tr><th rowspan="2">Gating Inputs</th><th rowspan="2">19LA</th><th colspan="2">CFAD</th><th colspan="2">Codecfake</th><th rowspan="2">21LA</th><th rowspan="2">21DF</th><th rowspan="2">ADD2022</th><th rowspan="2">CD-ADD</th><th rowspan="2">ITW</th><th rowspan="2">SONAR</th><th rowspan="2">Mean</th></tr>
<tr><th>Seen</th><th>Unseen</th><th>Seen</th><th>Unseen</th></tr>
</thead>
<tbody>
<tr><td>e<sub>shared</sub></td><td align="right"><strong>1.58</strong></td><td align="right">2.09</td><td align="right">24.58</td><td align="right"><strong>0.60</strong></td><td align="right"><strong>29.41</strong></td><td align="right">17.68</td><td align="right">8.33</td><td align="right">10.30</td><td align="right">18.57</td><td align="right">11.37</td><td align="right">20.24</td><td align="right">14.07</td></tr>
<tr><td>c<sub>domain</sub></td><td align="right">3.39</td><td align="right">4.87</td><td align="right"><strong>24.00</strong></td><td align="right">0.62</td><td align="right">34.94</td><td align="right">14.99</td><td align="right">6.54</td><td align="right">10.06</td><td align="right">12.32</td><td align="right">11.65</td><td align="right">25.03</td><td align="right">13.49</td></tr>
<tr><td>s</td><td align="right">3.39</td><td align="right">4.77</td><td align="right">24.16</td><td align="right">0.61</td><td align="right">34.89</td><td align="right">14.96</td><td align="right">6.53</td><td align="right">10.09</td><td align="right">12.28</td><td align="right">11.72</td><td align="right">25.15</td><td align="right">13.50</td></tr>
<tr><td>[e<sub>shared</sub>; c<sub>domain</sub>]</td><td align="right">2.15</td><td align="right">2.03</td><td align="right">24.56</td><td align="right">0.68</td><td align="right">32.62</td><td align="right">18.05</td><td align="right">8.45</td><td align="right">10.32</td><td align="right">18.53</td><td align="right">11.32</td><td align="right">20.62</td><td align="right">14.48</td></tr>
<tr><td>[e<sub>shared</sub>; s]</td><td align="right">2.04</td><td align="right">2.18</td><td align="right">24.01</td><td align="right">0.68</td><td align="right">30.49</td><td align="right">16.80</td><td align="right">7.39</td><td align="right">10.03</td><td align="right">16.94</td><td align="right">10.81</td><td align="right">20.19</td><td align="right">13.78</td></tr>
<tr><td>[c<sub>domain</sub>; s]</td><td align="right">3.74</td><td align="right">4.81</td><td align="right">24.03</td><td align="right">0.62</td><td align="right">34.97</td><td align="right">14.98</td><td align="right">6.53</td><td align="right">10.08</td><td align="right">12.32</td><td align="right">11.66</td><td align="right">25.10</td><td align="right">13.53</td></tr>
<tr><td>[e<sub>shared</sub>; c<sub>domain</sub>; s]</td><td align="right">1.59</td><td align="right"><strong>1.99</strong></td><td align="right">24.34</td><td align="right">0.64</td><td align="right">31.23</td><td align="right"><strong>14.04</strong></td><td align="right"><strong>6.06</strong></td><td align="right"><strong>9.86</strong></td><td align="right"><strong>12.05</strong></td><td align="right"><strong>9.89</strong></td><td align="right"><strong>19.30</strong></td><td align="right"><strong>11.91</strong></td></tr>
</tbody>
</table>

## Ablation results of L<sub>domain</sub> (EER %)

<table>
<thead>
<tr><th rowspan="2">Loss Configurations</th><th rowspan="2">19LA</th><th colspan="2">CFAD</th><th colspan="2">Codecfake</th><th rowspan="2">21LA</th><th rowspan="2">21DF</th><th rowspan="2">ADD2022</th><th rowspan="2">CD-ADD</th><th rowspan="2">ITW</th><th rowspan="2">SONAR</th><th rowspan="2">Mean</th></tr>
<tr><th>Seen</th><th>Unseen</th><th>Seen</th><th>Unseen</th></tr>
</thead>
<tbody>
<tr><td>w/o L<sub>domain</sub></td><td align="right">1.86</td><td align="right">2.60</td><td align="right">24.64</td><td align="right">0.76</td><td align="right"><strong>18.94</strong></td><td align="right">18.46</td><td align="right">12.64</td><td align="right">10.16</td><td align="right">33.53</td><td align="right">21.76</td><td align="right">20.01</td><td align="right">15.03</td></tr>
<tr><td>w/ L<sub>domain</sub></td><td align="right"><strong>1.59</strong></td><td align="right"><strong>1.99</strong></td><td align="right"><strong>24.34</strong></td><td align="right"><strong>0.64</strong></td><td align="right">31.23</td><td align="right"><strong>14.04</strong></td><td align="right"><strong>6.06</strong></td><td align="right"><strong>9.86</strong></td><td align="right"><strong>12.05</strong></td><td align="right"><strong>9.89</strong></td><td align="right"><strong>19.30</strong></td><td align="right"><strong>11.91</strong></td></tr>
</tbody>
</table>

## Sensitivity to the fusion coefficient α (EER %)

<table>
<thead>
<tr><th rowspan="2">α</th><th rowspan="2">19LA</th><th colspan="2">CFAD</th><th colspan="2">Codecfake</th><th rowspan="2">21LA</th><th rowspan="2">21DF</th><th rowspan="2">ADD2022</th><th rowspan="2">CD-ADD</th><th rowspan="2">ITW</th><th rowspan="2">SONAR</th><th rowspan="2">Mean</th></tr>
<tr><th>Seen</th><th>Unseen</th><th>Seen</th><th>Unseen</th></tr>
</thead>
<tbody>
<tr><td>0.00</td><td align="right">0.75</td><td align="right"><strong>0.65</strong></td><td align="right">24.27</td><td align="right">0.15</td><td align="right">16.80</td><td align="right">18.05</td><td align="right">25.06</td><td align="right">11.77</td><td align="right">31.86</td><td align="right">22.62</td><td align="right">21.28</td><td align="right">15.75</td></tr>
<tr><td>0.01</td><td align="right">0.75</td><td align="right">0.69</td><td align="right">24.29</td><td align="right">0.14</td><td align="right"><strong>16.09</strong></td><td align="right">13.16</td><td align="right">8.18</td><td align="right"><strong>9.07</strong></td><td align="right">11.26</td><td align="right">9.30</td><td align="right">21.20</td><td align="right">10.38</td></tr>
<tr><td>0.02</td><td align="right">0.73</td><td align="right">0.71</td><td align="right">24.31</td><td align="right"><strong>0.13</strong></td><td align="right">16.16</td><td align="right">12.88</td><td align="right">6.81</td><td align="right">9.10</td><td align="right">10.39</td><td align="right"><strong>9.20</strong></td><td align="right">20.79</td><td align="right"><strong>10.11</strong></td></tr>
<tr><td>0.03</td><td align="right">0.72</td><td align="right">0.74</td><td align="right">24.31</td><td align="right"><strong>0.13</strong></td><td align="right">16.55</td><td align="right"><strong>12.84</strong></td><td align="right">6.47</td><td align="right">9.14</td><td align="right">10.36</td><td align="right">9.26</td><td align="right">20.85</td><td align="right">10.12</td></tr>
<tr><td>0.04</td><td align="right">0.71</td><td align="right">0.78</td><td align="right">24.33</td><td align="right"><strong>0.13</strong></td><td align="right">17.18</td><td align="right">12.91</td><td align="right">6.31</td><td align="right">9.20</td><td align="right"><strong>10.32</strong></td><td align="right">9.30</td><td align="right">20.85</td><td align="right">10.18</td></tr>
<tr><td>0.05</td><td align="right">0.71</td><td align="right">0.81</td><td align="right">24.37</td><td align="right">0.14</td><td align="right">17.86</td><td align="right">12.96</td><td align="right">6.23</td><td align="right">9.20</td><td align="right">10.35</td><td align="right">9.28</td><td align="right">20.62</td><td align="right">10.23</td></tr>
<tr><td>0.08</td><td align="right">0.68</td><td align="right">0.87</td><td align="right">24.36</td><td align="right">0.14</td><td align="right">19.81</td><td align="right">13.07</td><td align="right">6.10</td><td align="right">9.22</td><td align="right">10.50</td><td align="right">9.32</td><td align="right">20.54</td><td align="right">10.42</td></tr>
<tr><td>0.10</td><td align="right">0.67</td><td align="right">0.89</td><td align="right">24.36</td><td align="right">0.14</td><td align="right">20.88</td><td align="right">13.12</td><td align="right">6.05</td><td align="right">9.25</td><td align="right">10.57</td><td align="right">9.36</td><td align="right">20.44</td><td align="right">10.52</td></tr>
<tr><td>0.20</td><td align="right">0.63</td><td align="right">0.93</td><td align="right">24.29</td><td align="right">0.15</td><td align="right">23.77</td><td align="right">13.32</td><td align="right"><strong>6.00</strong></td><td align="right">9.30</td><td align="right">10.79</td><td align="right">9.39</td><td align="right">20.01</td><td align="right">10.78</td></tr>
<tr><td>0.50</td><td align="right"><strong>0.59</strong></td><td align="right">1.08</td><td align="right"><strong>24.13</strong></td><td align="right">0.18</td><td align="right">26.32</td><td align="right">13.49</td><td align="right">6.01</td><td align="right">9.40</td><td align="right">11.08</td><td align="right">9.48</td><td align="right"><strong>19.48</strong></td><td align="right">11.02</td></tr>
</tbody>
</table>

## Performance comparison of fused systems (EER %)

<table>
<thead>
<tr><th rowspan="2">Systems</th><th rowspan="2">19LA</th><th colspan="2">CFAD</th><th colspan="2">Codecfake</th><th rowspan="2">21LA</th><th rowspan="2">21DF</th><th rowspan="2">ADD2022</th><th rowspan="2">CD-ADD</th><th rowspan="2">ITW</th><th rowspan="2">SONAR</th><th rowspan="2">Mean</th></tr>
<tr><th>Seen</th><th>Unseen</th><th>Seen</th><th>Unseen</th></tr>
</thead>
<tbody>
<tr><td>Feature-Concat MoE-C [16]</td><td align="right">0.75</td><td align="right">0.96</td><td align="right">24.28</td><td align="right">0.14</td><td align="right">16.77</td><td align="right"><strong>12.64</strong></td><td align="right">7.07</td><td align="right">9.61</td><td align="right">11.07</td><td align="right">11.55</td><td align="right">21.63</td><td align="right">10.59</td></tr>
<tr><td>Transformer-Gated MoE-C [18]</td><td align="right">0.75</td><td align="right">0.89</td><td align="right"><strong>24.27</strong></td><td align="right">0.14</td><td align="right">16.28</td><td align="right">13.11</td><td align="right">7.51</td><td align="right">9.60</td><td align="right">11.18</td><td align="right">11.85</td><td align="right">21.50</td><td align="right">10.64</td></tr>
<tr><td>Ensemble-C [19]</td><td align="right">0.74</td><td align="right"><strong>0.59</strong></td><td align="right">24.28</td><td align="right">0.14</td><td align="right">16.26</td><td align="right">13.81</td><td align="right">11.33</td><td align="right">9.48</td><td align="right">13.07</td><td align="right">11.12</td><td align="right">21.33</td><td align="right">11.11</td></tr>
<tr><td>DPG-MoE-C</td><td align="right"><strong>0.73</strong></td><td align="right">0.71</td><td align="right">24.31</td><td align="right"><strong>0.13</strong></td><td align="right"><strong>16.16</strong></td><td align="right">12.88</td><td align="right"><strong>6.81</strong></td><td align="right"><strong>9.10</strong></td><td align="right"><strong>10.39</strong></td><td align="right"><strong>9.20</strong></td><td align="right"><strong>20.79</strong></td><td align="right"><strong>10.11</strong></td></tr>
</tbody>
</table>

## Ablation results of domain prototypes (EER %)

<table>
<thead>
<tr><th rowspan="2">Systems</th><th rowspan="2">19LA</th><th colspan="2">CFAD</th><th colspan="2">Codecfake</th><th rowspan="2">21LA</th><th rowspan="2">21DF</th><th rowspan="2">ADD2022</th><th rowspan="2">CD-ADD</th><th rowspan="2">ITW</th><th rowspan="2">SONAR</th><th rowspan="2">Mean</th></tr>
<tr><th>Seen</th><th>Unseen</th><th>Seen</th><th>Unseen</th></tr>
</thead>
<tbody>
<tr><td>DPG-MoE (CFM)</td><td align="right"><strong>1.59</strong></td><td align="right"><strong>1.99</strong></td><td align="right"><strong>24.34</strong></td><td align="right"><strong>0.64</strong></td><td align="right"><strong>31.23</strong></td><td align="right"><strong>14.04</strong></td><td align="right"><strong>6.06</strong></td><td align="right">9.86</td><td align="right"><strong>12.05</strong></td><td align="right"><strong>9.89</strong></td><td align="right">19.30</td><td align="right"><strong>11.91</strong></td></tr>
<tr><td>DPG-MoE (K-means)</td><td align="right">1.89</td><td align="right"><strong>1.99</strong></td><td align="right">24.47</td><td align="right">0.69</td><td align="right">34.27</td><td align="right">14.17</td><td align="right">7.47</td><td align="right"><strong>9.55</strong></td><td align="right">14.30</td><td align="right">10.54</td><td align="right"><strong>19.17</strong></td><td align="right">12.59</td></tr>
</tbody>
</table>

## Mean routing weights with and without L<sub>domain</sub> (%)

<table>
<thead>
<tr><th rowspan="2">Test condition</th><th colspan="3">w/o L<sub>domain</sub></th><th colspan="3">w/ L<sub>domain</sub></th></tr>
<tr><th>19LA</th><th>CFAD</th><th>Codecfake</th><th>19LA</th><th>CFAD</th><th>Codecfake</th></tr>
</thead>
<tbody>
<tr><td>19LA</td><td align="right">3.34</td><td align="right">10.04</td><td align="right">86.62</td><td align="right">31.81</td><td align="right">26.42</td><td align="right">41.77</td></tr>
<tr><td>CFAD Seen</td><td align="right">0.66</td><td align="right">33.18</td><td align="right">66.16</td><td align="right">27.54</td><td align="right">38.47</td><td align="right">33.99</td></tr>
<tr><td>CFAD Unseen</td><td align="right">0.91</td><td align="right">41.43</td><td align="right">57.66</td><td align="right">26.25</td><td align="right">40.07</td><td align="right">33.68</td></tr>
<tr><td>Codecfake Seen</td><td align="right">3.17</td><td align="right">47.02</td><td align="right">49.81</td><td align="right">25.75</td><td align="right">37.44</td><td align="right">36.81</td></tr>
<tr><td>Codecfake Unseen</td><td align="right">3.12</td><td align="right">58.74</td><td align="right">38.14</td><td align="right">20.71</td><td align="right">40.66</td><td align="right">38.63</td></tr>
<tr><td>21LA</td><td align="right">2.46</td><td align="right">8.89</td><td align="right">88.66</td><td align="right">30.49</td><td align="right">24.75</td><td align="right">44.76</td></tr>
<tr><td>21DF</td><td align="right">0.99</td><td align="right">2.67</td><td align="right">96.34</td><td align="right">31.79</td><td align="right">25.89</td><td align="right">42.32</td></tr>
<tr><td>ADD2022</td><td align="right">0.66</td><td align="right">21.96</td><td align="right">77.38</td><td align="right">29.49</td><td align="right">36.80</td><td align="right">33.70</td></tr>
<tr><td>CD-ADD</td><td align="right">3.67</td><td align="right">4.55</td><td align="right">91.78</td><td align="right">31.33</td><td align="right">24.49</td><td align="right">44.18</td></tr>
<tr><td>ITW</td><td align="right">3.18</td><td align="right">23.66</td><td align="right">73.16</td><td align="right">29.77</td><td align="right">29.60</td><td align="right">40.63</td></tr>
<tr><td>SONAR</td><td align="right">12.64</td><td align="right">35.03</td><td align="right">52.33</td><td align="right">30.48</td><td align="right">32.07</td><td align="right">37.46</td></tr>
</tbody>
</table>
